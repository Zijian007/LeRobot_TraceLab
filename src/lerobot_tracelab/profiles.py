"""Unified profile schema, YAML loader, and declarative disk-metadata auto-detection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

POSE_SOURCES = ("state", "action", "both")

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = _REPO_ROOT / "profiles.yaml"

_CAMERA_ROLE_ORDER = ("head", "left_wrist", "right_wrist")


def normalize_pose_source(value: str | None) -> str:
    """Return ``state`` / ``action`` / ``both``. Empty defaults to ``state``."""
    source = (value or "state").strip().lower()
    if source not in POSE_SOURCES:
        raise ValueError(f"pose_source 必须是 {', '.join(POSE_SOURCES)}，收到 {value!r}")
    return source


class StrictModel(BaseModel):
    """Reject unknown config keys and non-finite numbers."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ProfileConfig(StrictModel):
    """Declarative mapping from LeRobot v2.1 columns/videos to viewer traces."""

    label: str | None = None
    auto_detect_meta: bool = False
    frame_label: str = "局部"
    video_key: str = Field(min_length=1)
    video_keys: list[str] | None = None
    arms_key: str = Field(min_length=1)
    action_arms_key: str | None = None
    lr_xyz_indices: tuple[int, int, int, int, int, int]
    lr_xyz_direction: tuple[float, float, float, float, float, float]
    lr_xyz_offset_m: tuple[float, float, float, float, float, float] = (0, 0, 0, 0, 0, 0)
    lr_grip_offset_m: tuple[float, float, float, float, float, float] = (0, 0, 0, 0, 0, 0)
    lr_grip_indices: tuple[int, int] | None = None
    pose_names: list[str] | None = None

    @property
    def supports_pose_source(self) -> bool:
        return bool(self.action_arms_key)

    def display_label(self, profile_id: str) -> str:
        return self.label or profile_id

    @field_validator("lr_xyz_indices")
    @classmethod
    def check_indices(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(v < 0 for v in value):
            raise ValueError("lr_xyz_indices 必须为非负整数")
        return value

    @field_validator("lr_xyz_direction")
    @classmethod
    def check_direction(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if any(v not in (-1, 1) for v in value):
            raise ValueError("lr_xyz_direction 只能包含 1 或 -1")
        return value

    @field_validator("video_keys")
    @classmethod
    def check_video_keys(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        return cleaned or None

    @field_validator("lr_grip_indices")
    @classmethod
    def check_grip_indices(cls, value: tuple[int, int] | None) -> tuple[int, int] | None:
        if value is not None and any(v < 0 for v in value):
            raise ValueError("lr_grip_indices 必须为非负整数")
        return value

    @field_validator("pose_names")
    @classmethod
    def check_pose_names(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if not value or any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError("pose_names 必须为非空字符串列表")
        return value


class ProfilesFileConfig(StrictModel):
    """Top-level schema for ``profiles.yaml``."""

    schema_version: str = "1"
    default_profile: str | None = None
    profiles: dict[str, ProfileConfig] = Field(min_length=1)


def load_profiles(config_path: Path | None = None) -> ProfilesFileConfig:
    """Load and validate ``profiles.yaml`` using ``yaml.safe_load``."""
    path = config_path if config_path is not None else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    parsed = ProfilesFileConfig.model_validate(raw)
    if parsed.default_profile and parsed.default_profile not in parsed.profiles:
        raise ValueError(f"default_profile={parsed.default_profile!r} 不在 profiles 中")
    return parsed


def _xyz_indices_from_names(
    names: Sequence[str],
    sides: Sequence[str] = ("left", "right"),
) -> tuple[int, int, int, int, int, int]:
    indices = tuple(list(names).index(f"{side}_{axis}") for side in sides for axis in ("x", "y", "z"))
    if len(indices) != 6:
        raise ValueError(f"pose xyz layout must yield 6 indices, got {indices}")
    return indices  # type: ignore[return-value]


def _recorded_video_keys(features: Mapping[str, Any], candidates: Sequence[str]) -> list[str]:
    return [
        key
        for key in candidates
        if isinstance(features.get(key), Mapping) and features[key].get("dtype") == "video"
    ]


def apply_dataset_metadata(
    spec: ProfileConfig,
    info: Mapping[str, Any] | None,
) -> tuple[ProfileConfig, list[str], dict[str, list[str]]]:
    """Resolve effective profile, video keys, and layout overrides from ``meta/info.json``.

    Returns ``(effective_spec, effective_video_keys, layout_names_by_field)``.
    Only profiles with ``auto_detect_meta=True`` adapt keys from disk metadata;
    explicit profiles keep their configured keys verbatim.
    """
    updates: dict[str, Any] = {}
    layout_names: dict[str, list[str]] = {}
    video_keys = list(spec.video_keys) if spec.video_keys else [spec.video_key]
    if spec.video_key not in video_keys:
        video_keys.insert(0, spec.video_key)

    if not spec.auto_detect_meta or not isinstance(info, Mapping):
        return spec, video_keys, layout_names

    export_meta = info.get("wholebody_export")
    if isinstance(export_meta, Mapping):
        if export_meta.get("ee_frame") == "flange" and spec.frame_label == "局部":
            updates["frame_label"] = "法兰"
        keys = export_meta.get("keys")
        if isinstance(keys, Mapping):
            state_pose = keys.get("state_pose")
            if isinstance(state_pose, str) and state_pose:
                updates["arms_key"] = state_pose
            action_pose = keys.get("action_pose")
            if isinstance(action_pose, str) and action_pose:
                updates["action_arms_key"] = action_pose
            role_videos = [
                keys[role]
                for role in _CAMERA_ROLE_ORDER
                if isinstance(keys.get(role), str) and keys[role]
            ]
            if role_videos:
                video_keys = role_videos
                updates["video_key"] = role_videos[0]
                updates["video_keys"] = role_videos

        layouts = export_meta.get("layouts")
        if isinstance(layouts, Mapping):
            arms_key = updates.get("arms_key", spec.arms_key)
            action_key = updates.get("action_arms_key", spec.action_arms_key)
            for role, field_name in (("state_pose", arms_key), ("action_pose", action_key)):
                layout = layouts.get(role)
                if not isinstance(layout, Mapping):
                    continue
                names = layout.get("names")
                if not isinstance(names, Sequence) or isinstance(names, str) or not all(isinstance(n, str) for n in names):
                    continue
                name_list = list(names)
                if field_name:
                    layout_names[field_name] = name_list
                if role == "state_pose" or "lr_xyz_indices" not in updates:
                    try:
                        updates["lr_xyz_indices"] = _xyz_indices_from_names(name_list)
                        updates["pose_names"] = name_list
                    except ValueError:
                        pass
                    if "left_gripper" in name_list and "right_gripper" in name_list:
                        updates["lr_grip_indices"] = (
                            name_list.index("left_gripper"),
                            name_list.index("right_gripper"),
                        )

    effective = spec.model_copy(update=updates) if updates else spec
    features = info.get("features")
    if isinstance(features, Mapping):
        video_keys = _recorded_video_keys(features, video_keys)
    return effective, video_keys, layout_names
