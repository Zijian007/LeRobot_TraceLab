"""Generic LeRobot v2.1 dataset discovery, sandbox enforcement, and episode metadata."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_SCAN_MAX_DEPTH = 4
DEFAULT_DATA_ROOT = Path.cwd()
_DATA_ROOT: Path | None = None


def set_data_root(path: Path | str | None) -> Path:
    """Set the dataset sandbox root. ``None`` restores ``DEFAULT_DATA_ROOT``."""
    global _DATA_ROOT
    if path is None:
        _DATA_ROOT = None
        return get_data_root()
    resolved = Path(path).expanduser().resolve()
    _DATA_ROOT = resolved
    return resolved


def get_data_root() -> Path:
    return (_DATA_ROOT or DEFAULT_DATA_ROOT).expanduser().resolve()


def _episode_count(dataset: Path) -> int:
    path = dataset / "meta" / "episodes.jsonl"
    if not path.is_file():
        return 0
    try:
        with path.open(encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except OSError:
        return 0


def _task_text_from_row(row: Mapping[str, Any]) -> str | None:
    tasks = row.get("tasks")
    if isinstance(tasks, list) and tasks:
        text = tasks[0]
        return text.strip() if isinstance(text, str) and text.strip() else None
    if isinstance(tasks, str) and tasks.strip():
        return tasks.strip()
    return None


def dataset_fps(dataset: Path) -> float | None:
    """Read ``meta/info.json`` fps; ``None`` if missing or invalid."""
    path = Path(dataset) / "meta" / "info.json"
    if not path.is_file():
        return None
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    if not isinstance(info, dict) or "fps" not in info:
        return None
    try:
        fps = float(info["fps"])
    except (TypeError, ValueError):
        return None
    if fps != fps or fps <= 0:
        return None
    return fps


def summarize_dataset(episodes: list[Mapping[str, Any]], fps: float | None = None) -> dict[str, Any]:
    """Aggregate episode rows into scene totals for the picker and overview bar."""
    outcomes: dict[str, int] = {}
    outcome_frames: dict[str, int] = {}
    unlabeled = 0
    total_frames = 0
    missing_length = 0
    tasks: dict[tuple[str, str], dict[str, Any]] = {}
    for episode in episodes:
        outcome = episode.get("outcome")
        named = isinstance(outcome, str) and outcome
        if named:
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
        else:
            unlabeled += 1
        raw_length = episode.get("length")
        length = raw_length if isinstance(raw_length, int) and not isinstance(raw_length, bool) and raw_length >= 0 else None
        if length is None:
            missing_length += 1
        else:
            total_frames += length
            if named:
                outcome_frames[outcome] = outcome_frames.get(outcome, 0) + length
        task_id = episode.get("task_id") if isinstance(episode.get("task_id"), str) else None
        task = episode.get("task") if isinstance(episode.get("task"), str) else None
        key = (task_id or "", task or "")
        entry = tasks.get(key)
        if entry is None:
            entry = {"task_id": task_id, "task": task, "episodes": 0, "frames": 0}
            tasks[key] = entry
        entry["episodes"] += 1
        if length is not None:
            entry["frames"] += length

    task_rows = sorted(
        tasks.values(),
        key=lambda row: (row["task_id"] is None, row["task_id"] or "", row["task"] or ""),
    )
    valid_fps = fps if isinstance(fps, (int, float)) and fps == fps and fps > 0 else None
    duration_s = round(total_frames / valid_fps, 1) if valid_fps and total_frames else None
    outcome_duration_s = (
        {key: round(frames / valid_fps, 1) for key, frames in outcome_frames.items()} if valid_fps else {}
    )
    return {
        "episodes": len(episodes),
        "outcomes": outcomes,
        "outcome_frames": outcome_frames,
        "outcome_duration_s": outcome_duration_s,
        "unlabeled": unlabeled,
        "total_frames": total_frames,
        "missing_length": missing_length,
        "fps": valid_fps,
        "duration_s": duration_s,
        "tasks": task_rows,
    }


def list_dataset_episodes(dataset: Path) -> list[dict[str, Any]]:
    """Read ``meta/episodes.jsonl`` into picker rows sorted by ``episode_index``."""
    path = Path(dataset) / "meta" / "episodes.jsonl"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                try:
                    raw = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(raw, dict) or not isinstance(raw.get("episode_index"), int):
                    continue
                length = raw.get("length")
                rows.append(
                    {
                        "episode_index": int(raw["episode_index"]),
                        "length": int(length) if isinstance(length, int) else None,
                        "task": _task_text_from_row(raw),
                        "task_id": raw.get("task_id") if isinstance(raw.get("task_id"), str) else None,
                        "outcome": raw.get("outcome") if isinstance(raw.get("outcome"), str) else None,
                        "source_episode": (
                            raw.get("source_episode") if isinstance(raw.get("source_episode"), str) else None
                        ),
                    }
                )
    except OSError:
        return []
    rows.sort(key=lambda item: int(item["episode_index"]))
    return rows


def _dataset_row(dataset: Path, *, base: Path) -> dict[str, Any]:
    resolved = dataset.resolve()
    rel = resolved.relative_to(base)
    parts = rel.parts
    if not parts:
        label = resolved.name
    elif parts[-1] == "lerobot_v21" and len(parts) >= 2:
        label = " / ".join(parts[:-1])
    else:
        label = " / ".join(parts)
    return {
        "name": resolved.name,
        "path": str(resolved),
        "episodes": _episode_count(resolved),
        "label": label,
    }


def list_lerobot_v21_datasets(
    *,
    root: Path | None = None,
    max_depth: int = DEFAULT_SCAN_MAX_DEPTH,
) -> list[dict[str, Any]]:
    """Recursively discover LeRobot v2.1 datasets (directories with ``meta/info.json``) under ``root``.

    Stops descending once a dataset root is found so ``data/`` and ``videos/`` are never walked.
    Hidden directories (starting with ``.``) are skipped.
    """
    base = (root or get_data_root()).expanduser().resolve()
    if not base.is_dir():
        return []

    rows: list[dict[str, Any]] = []

    def _walk(current: Path, depth: int) -> None:
        if (current / "meta" / "info.json").is_file():
            rows.append(_dataset_row(current, base=base))
            return
        if depth >= max_depth:
            return
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for child in children:
            if child.name.startswith(".") or not child.is_dir():
                continue
            _walk(child, depth + 1)

    _walk(base, 0)
    return rows


def default_dataset_hint(*, root: Path | None = None) -> str:
    """Return the first discovered dataset path, or ``<data_root>`` if none exist yet."""
    base = (root or get_data_root()).expanduser().resolve()
    rows = list_lerobot_v21_datasets(root=base)
    if rows:
        return str(rows[0]["path"])
    return str(base)


def resolve_dataset(dataset_path: str | Path, *, root: Path | None = None) -> Path:
    """Require an existing LeRobot v2.1 directory inside ``--data-root``."""
    base = (root or get_data_root()).expanduser().resolve()
    dataset = Path(dataset_path).expanduser().resolve()
    if not dataset.is_dir():
        raise FileNotFoundError("数据集目录不存在")
    if not (dataset / "meta" / "info.json").is_file():
        raise ValueError("不是有效的 LeRobot v2.1 根目录（缺少 meta/info.json）")
    try:
        dataset.relative_to(base)
    except ValueError as exc:
        raise PermissionError(f"只能操作 --data-root 下的数据集（{base}）") from exc
    return dataset
