"""TraceLab field maps: Wholebody (disk ``wholebody_export`` + G2 fallback) and YAML profiles."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    from g2_policy_protocol.contracts.dataset import G2, G2LerobotContract
except ModuleNotFoundError:  # pragma: no cover - standalone without g2-policy-protocol
    G2 = None  # type: ignore[assignment]
    G2LerobotContract = Any  # type: ignore[assignment,misc]

WHOLEBODY_PROFILE_NAME = "Wholebody"
POSE_SOURCES = ("state", "action", "both")
RECORD_CHANNELS = ("vr", "gello", "sim")

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YAML_CONFIG_PATH = _REPO_ROOT / "ee_video_viewer.yaml"


def _resolve_default_data_root() -> Path:
    env_root = os.environ.get("TRACELAB_DATA_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser()
    sibling_recorded = _REPO_ROOT.parent / "wholebody" / "recorded"
    if sibling_recorded.exists():
        return sibling_recorded
    return Path.cwd()


DEFAULT_DATA_ROOT = _resolve_default_data_root()

# Fallback G2 layout constants used only when ``g2_policy_protocol`` is not installed.
_FALLBACK_G2_CAMERAS = (
    "observation.images.head_color",
    "observation.images.hand_left_color",
    "observation.images.hand_right_color",
)
_FALLBACK_G2_CAMERA_ROLES = ("head", "left_wrist", "right_wrist")
_FALLBACK_G2_POSE_NAMES = (
    "left_x", "left_y", "left_z",
    "left_rot6d_0", "left_rot6d_1", "left_rot6d_2", "left_rot6d_3", "left_rot6d_4", "left_rot6d_5",
    "left_gripper",
    "right_x", "right_y", "right_z",
    "right_rot6d_0", "right_rot6d_1", "right_rot6d_2", "right_rot6d_3", "right_rot6d_4", "right_rot6d_5",
    "right_gripper",
)
_FALLBACK_G2_STATE_POSE = "state.pose"
_FALLBACK_G2_ACTION_POSE = "action.pose"
_FALLBACK_G2_GRIPPER_INDICES = (9, 19)


def g2_pose_constants(contract: Any = None) -> tuple[str, str, int, tuple[str, ...]]:
    """Return ``(state_pose, action_pose, pose_dim, pose_names)``."""
    active = G2 if contract is None else contract
    if active is not None:
        return (
            active.columns.state_pose,
            active.columns.action_pose,
            int(active.pose.dim),
            tuple(active.pose.names),
        )
    return (
        _FALLBACK_G2_STATE_POSE,
        _FALLBACK_G2_ACTION_POSE,
        len(_FALLBACK_G2_POSE_NAMES),
        _FALLBACK_G2_POSE_NAMES,
    )


def normalize_pose_source(value: str | None) -> str:
    """Return ``state`` / ``action`` / ``both``. Empty → ``state``."""
    source = (value or "state").strip().lower()
    if source not in POSE_SOURCES:
        raise ValueError(f"pose_source 必须是 {', '.join(POSE_SOURCES)}，收到 {value!r}")
    return source


_DATA_ROOT: Path | None = None


def set_data_root(path: Path | str | None) -> Path:
    """Set the dataset sandbox. ``None`` restores ``DEFAULT_DATA_ROOT``."""
    global _DATA_ROOT
    if path is None:
        _DATA_ROOT = None
        return get_data_root()
    resolved = Path(path).expanduser().resolve()
    _DATA_ROOT = resolved
    return resolved


def get_data_root() -> Path:
    return (_DATA_ROOT or DEFAULT_DATA_ROOT).expanduser().resolve()


def _xyz_indices_from_names(
    names: Sequence[str],
    sides: Sequence[str] = ("left", "right"),
) -> tuple[int, int, int, int, int, int]:
    indices = tuple(
        list(names).index(f"{side}_{axis}")
        for side in sides
        for axis in ("x", "y", "z")
    )
    if len(indices) != 6:
        raise ValueError(f"pose xyz layout must yield 6 indices, got {indices}")
    return indices  # type: ignore[return-value]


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
    """Read ``meta/info.json`` fps; None if missing or invalid."""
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
    if fps != fps or fps <= 0:  # NaN or non-positive
        return None
    return fps


def summarize_dataset(episodes: list[Mapping[str, Any]], fps: float | None = None) -> dict[str, Any]:
    """Aggregate episode list into scene totals for the picker / overview bar."""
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
        length = episode.get("length")
        if isinstance(length, int):
            total_frames += length
            if named:
                outcome_frames[outcome] = outcome_frames.get(outcome, 0) + length
        else:
            missing_length += 1
        task_id = episode.get("task_id") if isinstance(episode.get("task_id"), str) else None
        task = episode.get("task") if isinstance(episode.get("task"), str) else None
        key = (task_id or "", task or "")
        bucket = tasks.setdefault(
            key,
            {"task_id": task_id, "task": task, "episodes": 0, "frames": 0},
        )
        bucket["episodes"] += 1
        if isinstance(length, int):
            bucket["frames"] += length
    preferred = ("success", "failure", "rejected", "unfinished")
    ordered: dict[str, int] = {name: outcomes[name] for name in preferred if name in outcomes}
    for name in sorted(key for key in outcomes if key not in ordered):
        ordered[name] = outcomes[name]
    duration_s = (total_frames / fps) if fps is not None and fps > 0 else None
    outcome_duration_s = (
        {name: frames / fps for name, frames in outcome_frames.items()}
        if fps is not None and fps > 0
        else {}
    )
    return {
        "episodes": len(episodes),
        "outcomes": ordered,
        "outcome_frames": {name: outcome_frames[name] for name in ordered if name in outcome_frames},
        "outcome_duration_s": {name: outcome_duration_s[name] for name in ordered if name in outcome_duration_s},
        "unlabeled": unlabeled,
        "total_frames": total_frames,
        "missing_length": missing_length,
        "fps": fps,
        "duration_s": duration_s,
        "tasks": sorted(
            tasks.values(),
            key=lambda item: (item["task_id"] is None, item["task_id"] or "", item["task"] or ""),
        ),
    }


def list_dataset_episodes(dataset: Path) -> list[dict[str, Any]]:
    """Read ``meta/episodes.jsonl`` for the episode picker."""
    path = Path(dataset) / "meta" / "episodes.jsonl"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                try:
                    index = int(row.get("episode_index", -1))
                except (TypeError, ValueError):
                    continue
                if index < 0:
                    continue
                length = row.get("length")
                try:
                    length_n = int(length) if length is not None else None
                except (TypeError, ValueError):
                    length_n = None
                outcome = row.get("outcome")
                source = row.get("source_episode")
                task_id = row.get("task_id")
                rows.append(
                    {
                        "episode_index": index,
                        "task": _task_text_from_row(row),
                        "task_id": str(task_id).strip() if task_id not in (None, "") else None,
                        "length": length_n,
                        "outcome": str(outcome).strip() if isinstance(outcome, str) and outcome.strip() else None,
                        "source_episode": (
                            str(source).strip() if isinstance(source, str) and source.strip() else None
                        ),
                    }
                )
    except OSError:
        return []
    rows.sort(key=lambda item: int(item["episode_index"]))
    return rows


def _dataset_row(dataset: Path, *, channel: str, scene: str) -> dict[str, Any]:
    label = f"{channel} / {scene}" if channel else scene
    return {
        "channel": channel,
        "scene": scene,
        "path": str(dataset.resolve()),
        "episodes": _episode_count(dataset),
        "label": label,
    }


def list_lerobot_v21_datasets(*, root: Path | None = None) -> list[dict[str, Any]]:
    """Scan ``--data-root`` for LeRobot v2.1 datasets.

    Prefer ``{root}/{vr,gello,sim}/<scene>/lerobot_v21`` (域控 recorded 布局).
    Otherwise ``root`` itself, then ``*/lerobot_v21``, then ``*/`` with ``meta/info.json``.
    """
    base = (root or get_data_root()).resolve()
    if not base.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    channel_hits = False
    for channel in RECORD_CHANNELS:
        channel_root = base / channel
        if not channel_root.is_dir():
            continue
        channel_hits = True
        for info in sorted(channel_root.glob("*/lerobot_v21/meta/info.json")):
            dataset = info.parent.parent
            scene = dataset.parent.relative_to(channel_root).as_posix()
            rows.append(_dataset_row(dataset, channel=channel, scene=scene))
    if channel_hits:
        return rows
    if (base / "meta" / "info.json").is_file():
        return [_dataset_row(base, channel="", scene=base.name)]
    for info in sorted(base.glob("*/lerobot_v21/meta/info.json")):
        dataset = info.parent.parent
        rows.append(_dataset_row(dataset, channel="", scene=dataset.parent.name))
    if rows:
        return rows
    for info in sorted(base.glob("*/meta/info.json")):
        dataset = info.parent.parent
        rows.append(_dataset_row(dataset, channel="", scene=dataset.name))
    return rows


def default_dataset_hint(*, root: Path | None = None) -> str:
    """Prefer first exported v2.1 root; else a typical VR path under the data root."""
    base = (root or get_data_root()).resolve()
    rows = list_lerobot_v21_datasets(root=base)
    if rows:
        return str(rows[0]["path"])
    return str(base / "vr" / "drink" / "lerobot_v21")


def resolve_dataset(dataset_path: str | Path, *, root: Path | None = None) -> Path:
    """Require a LeRobot v2.1 root inside ``--data-root``."""
    base = (root or get_data_root()).resolve()
    dataset = Path(dataset_path).expanduser().resolve()
    if not dataset.is_dir():
        raise FileNotFoundError("数据集目录不存在")
    if not (dataset / "meta" / "info.json").is_file():
        raise ValueError("不是有效的 LeRobot v2.1 根（缺 meta/info.json）")
    try:
        dataset.relative_to(base)
    except ValueError as exc:
        raise PermissionError(f"只能操作 --data-root 下的数据集（{base}）") from exc
    return dataset


def wholebody_profile(contract: G2LerobotContract | None = None) -> dict[str, Any]:
    """LeRobot v2.1 viewer map for a G2 export.

    Fallback when ``meta/info.json`` has no ``wholebody_export.keys``.
    Default trajectory is measured flange pose (``state.pose``); ``action_arms_key``
    holds the commanded pose column for Action / Both modes.
    """
    active = G2 if contract is None else contract
    if active is not None:
        video_keys = list(active.cameras.feature_keys)
        arms_key = active.columns.state_pose
        action_arms_key = active.columns.action_pose
        lr_xyz_indices = _xyz_indices_from_names(active.pose.names, active.pose.sides)
        lr_grip_indices = tuple(active.pose.gripper_indices)
    else:
        video_keys = list(_FALLBACK_G2_CAMERAS)
        arms_key = _FALLBACK_G2_STATE_POSE
        action_arms_key = _FALLBACK_G2_ACTION_POSE
        lr_xyz_indices = _xyz_indices_from_names(_FALLBACK_G2_POSE_NAMES)
        lr_grip_indices = _FALLBACK_G2_GRIPPER_INDICES
    return {
        "video_key": video_keys[0],
        "video_keys": video_keys,
        "arms_key": arms_key,
        "action_arms_key": action_arms_key,
        "lr_xyz_indices": lr_xyz_indices,
        "lr_xyz_direction": (1, 1, 1, 1, 1, 1),
        "lr_xyz_offset": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "lr_grip_offset": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "lr_grip_indices": lr_grip_indices,
    }


def profile_from_export_meta(
    export_meta: Mapping[str, Any] | None,
    contract: G2LerobotContract | None = None,
) -> dict[str, Any]:
    """Honor ``wholebody_export.keys`` / pose layout; fall back to the G2 contract."""
    active = G2 if contract is None else contract
    spec = wholebody_profile(active)
    if not isinstance(export_meta, Mapping):
        return spec
    camera_roles = active.cameras.roles if active is not None else _FALLBACK_G2_CAMERA_ROLES
    keys = export_meta.get("keys")
    if isinstance(keys, dict):
        recorded = keys.get("state_pose")
        if isinstance(recorded, str) and recorded:
            spec["arms_key"] = recorded
        recorded_action = keys.get("action_pose")
        if isinstance(recorded_action, str) and recorded_action:
            spec["action_arms_key"] = recorded_action
        cam = [
            keys[role]
            for role in camera_roles
            if isinstance(keys.get(role), str) and keys[role]
        ]
        if cam:
            spec["video_key"] = cam[0]
            spec["video_keys"] = list(cam)
    layouts = export_meta.get("layouts")
    pose_layout = layouts.get("state_pose") if isinstance(layouts, Mapping) else None
    if isinstance(pose_layout, Mapping):
        names = pose_layout.get("names")
        if isinstance(names, list) and names:
            try:
                spec["lr_xyz_indices"] = _xyz_indices_from_names([str(name) for name in names])
            except ValueError:
                pass
        grip = pose_layout.get("gripper_index") or pose_layout.get("gripper_indices")
        if isinstance(grip, list) and len(grip) >= 2:
            spec["lr_grip_indices"] = (int(grip[0]), int(grip[1]))
    elif isinstance(export_meta.get("gripper_index"), list) and len(export_meta["gripper_index"]) >= 2:
        grip = export_meta["gripper_index"]
        spec["lr_grip_indices"] = (int(grip[0]), int(grip[1]))
    return spec
