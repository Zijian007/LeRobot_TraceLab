"""Hard-delete one episode from a LeRobot v2.1 dataset and renumber the rest.

Removes the parquet, camera MP4s and meta rows of ``episode_index``, then shifts
later episodes down by one (file names and parquet ``episode_index`` / ``index``).
Holds episode_recorder's dataset lock, so it never interleaves with a recorder commit
(the recorder re-reads the dataset on every commit). ``meta/tasks.jsonl`` is kept.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from episode_recorder.server.dataset import (
    DEFAULT_CHUNKS_SIZE,
    V21,
    V21_DATA_PATH,
    V21_VIDEO_PATH,
    DatasetBusyError,
    dataset_write_lock,
    read_jsonl,
    write_json,
    write_jsonl,
)


class DeleteEpisodeError(ValueError):
    """User-facing delete failure (missing episode, dataset busy, bad layout)."""


def delete_episode_v21(root: Path, episode_index: int) -> dict[str, Any]:
    """Hard-delete ``episode_index`` and renumber later episodes.

    Returns ``{deleted, remaining, frames_removed, dataset_path}``.
    """
    root = Path(root).expanduser().resolve()
    if episode_index < 0:
        raise DeleteEpisodeError("episode_index 必须 >= 0")
    if not (root / "meta" / "info.json").is_file():
        raise DeleteEpisodeError("不是有效的 LeRobot 根（缺 meta/info.json）")
    try:
        with dataset_write_lock(root):
            return _delete_locked(root, episode_index)
    except DatasetBusyError as exc:
        raise DeleteEpisodeError(f"数据集正在写入（录制进程提交中）；稍后重试：{exc}") from exc


def _delete_locked(root: Path, episode_index: int) -> dict[str, Any]:
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    if str(info.get("codebase_version") or "") != V21:
        raise DeleteEpisodeError(f"仅支持 {V21}，当前为 {info.get('codebase_version')!r}")
    layout = _Layout(root, info)

    episodes_path = root / "meta" / "episodes.jsonl"
    stats_path = root / "meta" / "episodes_stats.jsonl"
    by_index = {int(row["episode_index"]): row for row in read_jsonl(episodes_path)
                if row.get("episode_index") is not None}
    if episode_index not in by_index:
        raise DeleteEpisodeError(f"找不到 episode_index={episode_index}")
    total = len(by_index)
    if set(by_index) != set(range(total)):
        raise DeleteEpisodeError("episodes.jsonl 的 episode_index 不连续，拒绝自动重编号")
    target = by_index[episode_index]
    try:
        frames_removed = int(target.get("length") or 0)
    except (TypeError, ValueError) as exc:
        raise DeleteEpisodeError("目标集 length 无效") from exc
    if frames_removed < 0:
        raise DeleteEpisodeError("目标集 length 无效")

    # 1) Remove the target's media.
    _unlink(layout.data(episode_index))
    for path in layout.videos(episode_index):
        _unlink(path)

    # 2) Shift later episodes down (low → high, so each destination slot is free).
    for old_index in range(episode_index + 1, total):
        source = layout.data(old_index)
        if not source.is_file():
            raise DeleteEpisodeError(f"缺少 parquet：{source}")
        _shift_parquet(source, layout.data(old_index - 1), new_episode_index=old_index - 1,
                       index_delta=frames_removed)
        _move_videos(layout.videos(old_index), layout.videos(old_index - 1))

    # 3) Meta rows.
    episodes = _renumbered(by_index.values(), episode_index)
    write_jsonl(episodes_path, episodes)
    if stats_path.is_file():
        write_jsonl(stats_path, _renumbered(read_jsonl(stats_path), episode_index))

    # 4) info.json totals.
    remaining = total - 1
    total_frames = int(info.get("total_frames") or 0) - frames_removed
    info["total_episodes"] = remaining
    info["total_frames"] = total_frames if total_frames >= 0 else sum(int(r.get("length") or 0) for r in episodes)
    info["total_videos"] = remaining * len(layout.video_keys)
    info["total_chunks"] = max(1, math.ceil(remaining / layout.chunks_size)) if remaining else 0
    info["splits"] = {"train": f"0:{remaining}"}
    write_json(root / "meta" / "info.json", info)

    return {
        "deleted": episode_index,
        "remaining": remaining,
        "frames_removed": frames_removed,
        "dataset_path": str(root),
    }


class _Layout:
    """v2.1 file paths of one dataset."""

    def __init__(self, root: Path, info: dict[str, Any]) -> None:
        self.root = root
        self.chunks_size = int(info.get("chunks_size") or DEFAULT_CHUNKS_SIZE)
        self.video_keys = [key for key, feature in (info.get("features") or {}).items()
                           if isinstance(feature, dict) and feature.get("dtype") == "video"]

    def data(self, episode_index: int) -> Path:
        chunk = episode_index // self.chunks_size
        return self.root / V21_DATA_PATH.format(episode_chunk=chunk, episode_index=episode_index)

    def videos(self, episode_index: int) -> list[Path]:
        chunk = episode_index // self.chunks_size
        return [self.root / V21_VIDEO_PATH.format(episode_chunk=chunk, video_key=key, episode_index=episode_index)
                for key in self.video_keys]


def _renumbered(rows, deleted: int) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        try:
            index = int(row.get("episode_index"))
        except (TypeError, ValueError):
            continue
        if index != deleted:
            out.append({**row, "episode_index": index - 1 if index > deleted else index})
    return sorted(out, key=lambda row: row["episode_index"])


def _unlink(path: Path) -> None:
    if path.is_file() or path.is_symlink():
        path.unlink()


def _shift_parquet(source: Path, target: Path, *, new_episode_index: int, index_delta: int) -> None:
    table = pq.read_table(source)
    if "episode_index" not in table.column_names or "index" not in table.column_names:
        raise DeleteEpisodeError(f"{source.name} 缺少 episode_index/index 列，无法重编号")
    columns = {}
    for name in table.column_names:
        column = table[name]
        if name == "episode_index":
            columns[name] = pa.array([new_episode_index] * table.num_rows, type=column.type)
        elif name == "index":
            columns[name] = pa.array([int(v) - index_delta for v in column.to_pylist()], type=column.type)
        else:
            columns[name] = column
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    pq.write_table(pa.table(columns), temporary)
    temporary.replace(target)
    if source.resolve() != target.resolve():
        _unlink(source)


def _move_videos(sources: list[Path], targets: list[Path]) -> None:
    for source, target in zip(sources, targets, strict=True):
        if not source.exists():
            continue
        if target.exists():
            raise DeleteEpisodeError(f"目标视频已存在，无法重编号：{target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        source.replace(target)
