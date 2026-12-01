"""Unified LeRobot v2.1 EE trajectory, local frame, and camera viewer."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import secrets
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from threading import Lock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from lerobot_tracelab.profiles import (
    DEFAULT_DATA_ROOT,
    DEFAULT_YAML_CONFIG_PATH,
    POSE_SOURCES,
    WHOLEBODY_PROFILE_NAME,
    dataset_fps,
    default_dataset_hint,
    g2_pose_constants,
    get_data_root,
    list_dataset_episodes,
    list_lerobot_v21_datasets,
    normalize_pose_source,
    profile_from_export_meta,
    resolve_dataset,
    set_data_root,
    summarize_dataset,
    wholebody_profile,
)

try:
    from g2_policy_protocol.contracts.dataset import recorded_video_keys as _recorded_video_keys
    from g2_policy_protocol.processing.geometry import rotation_to_matrix as _rotation_to_matrix
except ModuleNotFoundError:  # pragma: no cover - standalone without g2-policy-protocol
    _recorded_video_keys = None
    _rotation_to_matrix = None

STATIC_DIR = Path(__file__).resolve().parent / "static"
HTML_PATH = STATIC_DIR / "index.html"
CONFIG_PATH: Path | None = DEFAULT_YAML_CONFIG_PATH if DEFAULT_YAML_CONFIG_PATH.is_file() else None
DEFAULT_PROFILE: str = WHOLEBODY_PROFILE_NAME

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
MEDIA: OrderedDict[str, tuple[Path, Path, tuple[int, int, int]]] = OrderedDict()
MEDIA_LOCK = Lock()


def _fallback_recorded_video_keys(
    features: Mapping[str, object] | None,
    candidate_keys: Sequence[str],
) -> tuple[str, ...]:
    if not isinstance(features, Mapping):
        return tuple(candidate_keys)
    return tuple(
        key
        for key in candidate_keys
        if isinstance(features.get(key), Mapping) and features[key].get("dtype") == "video"
    )


def _fallback_rotation_to_matrix(values: np.ndarray, representation: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if representation == "rot6d":
        a1 = arr[:, :3]
        b1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True)
        a2 = arr[:, 3:6]
        b2 = a2 - np.sum(b1 * a2, axis=1, keepdims=True) * b1
        b2 = b2 / np.linalg.norm(b2, axis=1, keepdims=True)
        b3 = np.cross(b1, b2)
        return np.stack([b1, b2, b3], axis=-1)
    q = arr / np.linalg.norm(arr, axis=1, keepdims=True)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    out = np.empty((len(q), 3, 3), dtype=float)
    out[:, 0, 0] = 1 - 2 * (y * y + z * z)
    out[:, 0, 1] = 2 * (x * y - z * w)
    out[:, 0, 2] = 2 * (x * z + y * w)
    out[:, 1, 0] = 2 * (x * y + z * w)
    out[:, 1, 1] = 1 - 2 * (x * x + z * z)
    out[:, 1, 2] = 2 * (y * z - x * w)
    out[:, 2, 0] = 2 * (x * z - y * w)
    out[:, 2, 1] = 2 * (y * z + x * w)
    out[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return out


def recorded_video_keys(features: Mapping[str, object] | None, candidate_keys: Sequence[str]) -> list[str]:
    if _recorded_video_keys is not None:
        return list(_recorded_video_keys(features, candidate_keys))
    return list(_fallback_recorded_video_keys(features, candidate_keys))


def rotation_to_matrix(values: np.ndarray, representation: str) -> np.ndarray:
    if _rotation_to_matrix is not None:
        return _rotation_to_matrix(values, representation)
    return _fallback_rotation_to_matrix(values, representation)


class ReaderModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ProfileConfig(ReaderModel):
    video_key: str = Field(min_length=1)
    video_keys: list[str] | None = None
    arms_key: str = Field(min_length=1)
    action_arms_key: str | None = None  # commanded pose; Wholebody Action / Both
    lr_xyz_indices: tuple[int, int, int, int, int, int]
    lr_xyz_direction: tuple[float, float, float, float, float, float]
    lr_xyz_offset: tuple[float, float, float, float, float, float] = (0, 0, 0, 0, 0, 0)
    lr_grip_offset: tuple[float, float, float, float, float, float] = (0, 0, 0, 0, 0, 0)
    lr_grip_indices: tuple[int, int] | None = None  # left/right close_01 in arms_key

    @field_validator("lr_xyz_indices")
    @classmethod
    def check_indices(cls, value):
        if any(v < 0 for v in value):
            raise ValueError("lr_xyz_indices 必须为非负整数")
        return value

    @field_validator("lr_grip_indices")
    @classmethod
    def check_grip_indices(cls, value):
        if value is None:
            return None
        if any(v < 0 for v in value):
            raise ValueError("lr_grip_indices 必须为非负整数")
        return value

    @field_validator("lr_xyz_direction")
    @classmethod
    def check_direction(cls, value):
        if any(v not in (-1, 1) for v in value):
            raise ValueError("lr_xyz_direction 必须只包含 -1 或 1")
        return value

    @field_validator("video_keys")
    @classmethod
    def check_video_keys(cls, value):
        if value is None:
            return None
        keys = [key.strip() for key in value if isinstance(key, str) and key.strip()]
        if not keys:
            return None
        if len(keys) > 6:
            raise ValueError("video_keys 最多 6 路")
        if len(set(keys)) != len(keys):
            raise ValueError("video_keys 不能重复")
        return keys


class ViewerYamlConfig(ReaderModel):
    profiles: dict[str, ProfileConfig] = Field(min_length=1)


def _load_yaml_profiles() -> dict[str, ProfileConfig]:
    if CONFIG_PATH is None or not CONFIG_PATH.is_file():
        return {}
    try:
        raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        parsed = ViewerYamlConfig.model_validate(raw)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError, ValueError) as exc:
        raise HTTPException(422, f"配置文件 {CONFIG_PATH.name} 错误：{exc}") from exc
    return {name: cfg for name, cfg in parsed.profiles.items() if name != WHOLEBODY_PROFILE_NAME}


def builtin_profiles() -> dict[str, ProfileConfig]:
    catalog: dict[str, ProfileConfig] = {
        WHOLEBODY_PROFILE_NAME: ProfileConfig.model_validate(wholebody_profile()),
    }
    catalog.update(_load_yaml_profiles())
    return catalog


def rotation_columns(feature, field, xyz_columns, width):
    """Identify quaternion columns from feature names or known generic layouts."""
    names = feature.get("names")
    if isinstance(names, list) and len(names) == 1 and isinstance(names[0], list):
        names = names[0]
    if isinstance(names, list) and len(names) == width and all(isinstance(n, str) for n in names):
        x, y, z = (names[i] for i in xyz_columns)
        if x.endswith("x") and [x[:-1] + axis for axis in "xyz"] == [x, y, z]:
            stem = x[:-1]
            candidates = [
                [stem + "q" + axis for axis in "xyzw"],
                [stem + "quat_" + axis for axis in "xyzw"],
                [stem + axis for axis in ("i", "j", "k", "w")],
                [stem + axis for axis in ("wx", "wy", "wz", "w")],
            ]
            if stem.endswith("pos_"):
                candidates.append([stem[:-4] + "quat_" + axis for axis in "xyzw"])
            for candidate in candidates:
                if all(names.count(n) == 1 for n in candidate):
                    return [names.index(n) for n in candidate]
        raise ValueError("无法从位姿分量名称识别四元数；请将夹爪偏移留空")
    start = xyz_columns[0]
    if tuple(xyz_columns) == (start, start + 1, start + 2):
        if field == "state.ee_pose" and width == 14 and start in (0, 7):
            return [start + i for i in (4, 5, 6, 3)]
        if field in ("observation.state_endpose_quat", "observation.state_tcp_endpose_quat") and width == 16 and start in (0, 8):
            return [start + i for i in (3, 4, 5, 6)]
    raise ValueError("缺少可识别的末端姿态布局；请将夹爪偏移留空")


def local_axes(values, feature, field, xyz_columns, direction):
    """Local XYZ unit vectors in displayed coordinates; invalid frames stay absent."""
    state_pose, action_pose, pose_dim, pose_names = g2_pose_constants()
    names = feature.get("names")
    if isinstance(names, list) and len(names) == 1 and isinstance(names[0], list):
        names = names[0]
    if names is None and field in (state_pose, action_pose) and values.shape[1] == pose_dim:
        names = list(pose_names)
    columns = None
    representation = "quaternion"
    if isinstance(names, list) and len(names) == values.shape[1] and all(isinstance(name, str) for name in names):
        x, y, z = (names[i] for i in xyz_columns)
        if x.endswith("x") and [x[:-1] + axis for axis in "xyz"] == [x, y, z]:
            rotation_names = [x[:-1] + f"rot6d_{i}" for i in range(6)]
            if all(names.count(name) == 1 for name in rotation_names):
                columns = [names.index(name) for name in rotation_names]
                representation = "rot6d"
    if columns is None:
        try:
            columns = rotation_columns(feature, field, xyz_columns, values.shape[1])
        except ValueError:
            return None
    rotation = values[:, columns]
    valid = np.isfinite(rotation).all(axis=1)
    # Do not turn missing, zero or collinear data into a fabricated identity frame.
    safe = np.where(valid[:, None], rotation, 0.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        first = safe[:, :3] if representation == "rot6d" else safe
        norm = np.linalg.norm(first, axis=1)
        valid &= np.isfinite(norm) & (norm > 1e-8)
        if representation == "rot6d":
            unit = first / np.maximum(norm[:, None], 1e-8)
            second = safe[:, 3:] - np.sum(unit * safe[:, 3:], axis=1, keepdims=True) * unit
            norm = np.linalg.norm(second, axis=1)
            valid &= np.isfinite(norm) & (norm > 1e-8)
    axes = np.zeros((len(values), 3, 3))
    if valid.any():
        # Rows are local X/Y/Z vectors; direction mirrors them just like the positions.
        axes[valid] = rotation_to_matrix(rotation[valid], representation).swapaxes(1, 2) * direction
    return [frame.tolist() if usable else None for frame, usable in zip(axes, valid, strict=True)]


def decode_arm_series(
    values: np.ndarray,
    spec: ProfileConfig,
    feature: dict,
    field: str,
    fps: float,
) -> dict[str, list | None]:
    """XYZ (+ optional grip/speed) from one pose column using the profile layout."""
    if values.ndim != 2 or values.shape[1] <= max(spec.lr_xyz_indices):
        raise HTTPException(422, f"{field} 维度不足，无法读取 XYZ 索引 {spec.lr_xyz_indices}")
    xyz = values[:, spec.lr_xyz_indices].copy()
    if any(spec.lr_grip_offset):
        for arm in range(2):
            if not any(spec.lr_grip_offset[arm * 3 : arm * 3 + 3]):
                continue
            rot = rotation_columns(
                feature,
                field,
                spec.lr_xyz_indices[arm * 3 : arm * 3 + 3],
                values.shape[1],
            )
            q = values[:, rot]
            norm = np.linalg.norm(q, axis=1, keepdims=True)
            if not np.isfinite(q).all() or np.any(norm < 1e-8):
                raise ValueError("工具变换需要有限且非零的四元数")
            q = q / norm
            offset = np.asarray(spec.lr_grip_offset[arm * 3 : arm * 3 + 3])
            cross = 2 * np.cross(q[:, :3], offset)
            xyz[:, arm * 3 : arm * 3 + 3] += offset + q[:, 3:4] * cross + np.cross(q[:, :3], cross)
    xyz = xyz * spec.lr_xyz_direction + spec.lr_xyz_offset
    left, right = xyz[:, :3], xyz[:, 3:]
    left_speed = np.linalg.norm(np.diff(left, axis=0), axis=1) * fps
    right_speed = np.linalg.norm(np.diff(right, axis=0), axis=1) * fps
    if not all(np.isfinite(value).all() for value in (left, right, left_speed, right_speed)):
        raise HTTPException(422, f"{field} 位置或速度包含 NaN/Inf")
    left_grip = right_grip = None
    grip_idx = spec.lr_grip_indices
    if grip_idx is not None and values.shape[1] > max(grip_idx):
        left_g = values[:, grip_idx[0]].astype(float, copy=False)
        right_g = values[:, grip_idx[1]].astype(float, copy=False)
        if np.isfinite(left_g).all() and np.isfinite(right_g).all():
            left_grip, right_grip = left_g.tolist(), right_g.tolist()
    return {
        "left": left.tolist(),
        "right": right.tolist(),
        "left_speed": [None, *left_speed.tolist()],
        "right_speed": [None, *right_speed.tolist()],
        "left_grip": left_grip,
        "right_grip": right_grip,
        "left_axes": local_axes(values, feature, field, spec.lr_xyz_indices[:3], spec.lr_xyz_direction[:3]),
        "right_axes": local_axes(values, feature, field, spec.lr_xyz_indices[3:], spec.lr_xyz_direction[3:]),
    }


def point_label_for(pose_source: str, tool_point: bool, *, flange: bool = False) -> str:
    base = "工具点" if tool_point else "法兰" if flange else "EE"
    if pose_source == "action":
        return f"{base} · action"
    if pose_source == "both":
        return f"{base} · state+action"
    return f"{base} · state"


@app.get("/api/profiles")
def profiles() -> dict:
    catalog = builtin_profiles()
    default_name = DEFAULT_PROFILE if DEFAULT_PROFILE in catalog else next(iter(catalog))
    return {
        "default_profile": default_name,
        "default_dataset_path": default_dataset_hint(),
        "default_pose_source": "state",
        "pose_sources": [{"id": name, "label": name.capitalize() if name != "both" else "Both"} for name in POSE_SOURCES],
        "profiles": [{"id": name, "label": name} for name in catalog],
    }


@app.get("/api/scenes")
def scenes() -> dict:
    """List exported LeRobot v2.1 roots under ``--data-root``."""
    rows = list_lerobot_v21_datasets()
    return {
        "default_dataset_path": default_dataset_hint(),
        "data_root": str(get_data_root()),
        "scenes": rows,
    }


def _http_dataset(dataset_path: str) -> Path:
    try:
        return resolve_dataset(dataset_path)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/episodes")
def episodes(dataset_path: str = Query(..., min_length=1, max_length=4096)) -> dict:
    """List episodes in a LeRobot v2.1 root (``meta/episodes.jsonl``)."""
    root = _http_dataset(dataset_path)
    rows = list_dataset_episodes(root)
    return {
        "dataset_path": str(root),
        "episodes": rows,
        "overview": summarize_dataset(rows, dataset_fps(root)),
    }


@app.delete("/api/episode")
def delete_episode(
    dataset_path: str = Query(..., min_length=1, max_length=4096),
    episode_index: int = Query(..., ge=0, le=1_000_000),
) -> dict:
    """Hard-delete one episode and renumber later ones (v2.1 only)."""
    try:
        from lerobot_tracelab.delete_v21 import (
            DeleteEpisodeError,
            delete_episode_v21,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "episode_recorder":
            raise
        raise HTTPException(503, "删除需要录制后端的数据集锁") from exc

    root = _http_dataset(dataset_path)
    try:
        result = delete_episode_v21(root, episode_index)
    except DeleteEpisodeError as exc:
        raise HTTPException(409 if "正在写入" in str(exc) else 422, str(exc)) from exc
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, pa.ArrowException) as exc:
        raise HTTPException(422, f"删除失败：{exc}") from exc
    with MEDIA_LOCK:
        MEDIA.clear()
    return result


@app.get("/api/profile-config")
def profile_config(profile: str = Query(..., min_length=1, max_length=128)) -> dict:
    catalog = builtin_profiles()
    if profile not in catalog:
        raise HTTPException(404, f"未知类别：{profile}")
    return catalog[profile].model_dump()


@app.post("/api/profile-config")
def update_profile_config(
    profile: str = Query(WHOLEBODY_PROFILE_NAME, min_length=1, max_length=128),
    update: ProfileConfig | None = Body(None),
) -> dict:
    if profile == WHOLEBODY_PROFILE_NAME or update is None:
        raise HTTPException(403, f"{WHOLEBODY_PROFILE_NAME} 映射来自 wholebody_export / G2 契约，请用自定义类别")
    if CONFIG_PATH is None or not CONFIG_PATH.is_file():
        raise HTTPException(403, "未配置可写的 YAML 类别文件")
    yaml_profiles = _load_yaml_profiles()
    if profile not in yaml_profiles and profile != "Custom":
        raise HTTPException(404, f"未知类别：{profile}")
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    raw.setdefault("profiles", {}).setdefault(profile, {}).update(update.model_dump(exclude_unset=True))
    try:
        ViewerYamlConfig.model_validate(raw)
        temp = CONFIG_PATH.with_suffix(CONFIG_PATH.suffix + ".tmp")
        temp.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
        temp.replace(CONFIG_PATH)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError, ValueError) as exc:
        raise HTTPException(422, f"配置保存失败：{exc}") from exc
    return {"profile": profile, "saved": True}


def dataset_file(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise HTTPException(403, "文件不在当前数据集目录内")
    if not resolved.is_file():
        raise HTTPException(404, f"找不到 {path.name}")
    return resolved


def episode_task(root: Path, episode: int) -> str | None:
    episodes_path = root / "meta/episodes.jsonl"
    if episodes_path.is_file() or episodes_path.is_symlink():
        try:
            path = dataset_file(episodes_path, root)
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if int(row.get("episode_index", -1)) != episode:
                        continue
                    tasks = row.get("tasks")
                    if isinstance(tasks, list) and tasks:
                        text = tasks[0]
                        return text.strip() if isinstance(text, str) and text.strip() else None
                    if isinstance(tasks, str) and tasks.strip():
                        return tasks.strip()
                    task_index = row.get("task_index")
                    if task_index is not None:
                        return task_from_index(root, int(task_index))
                    break
        except (OSError, UnicodeError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            pass
    return None


def task_from_index(root: Path, task_index: int) -> str | None:
    tasks_path = root / "meta/tasks.jsonl"
    if not (tasks_path.is_file() or tasks_path.is_symlink()):
        return None
    try:
        path = dataset_file(tasks_path, root)
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if int(row.get("task_index", -1)) == task_index:
                    text = row.get("task")
                    return text.strip() if isinstance(text, str) and text.strip() else None
    except (OSError, UnicodeError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None
    return None


def source_map(root: Path, episode: int, frames: int, warnings: list) -> list | None:
    path = root / "source_frame_map.csv"
    if not path.exists() and not path.is_symlink():
        return None
    path = dataset_file(path, root)
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if "episode_index" not in (reader.fieldnames or []):
                episodes = root.glob("data/chunk-*/episode_*.parquet")
                next(episodes, None)
                if next(episodes, None) is not None:
                    raise ValueError("多 episode 映射缺少 episode_index")
            result = []
            for row in reader:
                if "episode_index" in row and int(row["episode_index"]) != episode:
                    continue
                frame = int(row["source_frame"])
                if int(row["output_frame"]) != len(result) or frame < 0 or (result and frame <= result[-1]):
                    raise ValueError("来源映射必须连续且递增")
                result.append(frame)
                if len(result) > frames:
                    raise ValueError("映射长度过大")
        if len(result) != frames:
            raise ValueError("映射长度不符")
        return result
    except (OSError, UnicodeError, ValueError, KeyError, TypeError, csv.Error):
        warnings.append("来源映射无效，仅显示当前文件帧号")
        return None


def resolve_spec(profile: str | None, config_json: str | None, export_meta: dict | None) -> tuple[str, ProfileConfig]:
    if config_json:
        try:
            return "Custom", ProfileConfig.model_validate(json.loads(config_json))
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise HTTPException(422, f"自定义配置无效：{exc}") from exc
    catalog = builtin_profiles()
    name = profile or DEFAULT_PROFILE
    if name not in catalog:
        raise HTTPException(422, f"未知类别：{name}")
    if name == WHOLEBODY_PROFILE_NAME:
        return name, ProfileConfig.model_validate(profile_from_export_meta(export_meta))
    return name, catalog[name]


@app.get("/api/episode")
def episode(
    parquet_path: str | None = Query(None, min_length=1, max_length=4096),
    dataset_path: str | None = Query(None, min_length=1, max_length=4096),
    episode_index: int | None = Query(None, ge=0, le=1_000_000),
    profile: str | None = Query(None, min_length=1, max_length=128),
    config_json: str | None = Query(None, max_length=4096),
    pose_source: str | None = Query(None, min_length=1, max_length=16),
) -> dict:
    profile_name = profile or DEFAULT_PROFILE
    try:
        try:
            source = normalize_pose_source(pose_source)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if dataset_path is not None:
            root = _http_dataset(dataset_path)
            if episode_index is None:
                raise HTTPException(422, "请选择 episode 序号")
            pattern = f"data/chunk-*/episode_{episode_index:06d}.parquet"
            candidates = sorted(p for p in root.glob(pattern) if p.is_file())
            if len(candidates) != 1:
                raise HTTPException(
                    422 if candidates else 404,
                    f"episode {episode_index} 匹配到 {len(candidates)} 个文件：{pattern}",
                )
            parquet, number = candidates[0], episode_index
        elif parquet_path is not None:
            parquet = Path(parquet_path).expanduser().resolve()
            match = re.fullmatch(r"episode_(\d+)\.parquet", parquet.name)
            if not match or parquet.parent.parent.name != "data" or not re.fullmatch(r"chunk-\d+", parquet.parent.name):
                raise HTTPException(422, "parquet_path 需要 data/chunk-NNN/episode_NNNNNN.parquet")
            root, number = _http_dataset(str(parquet.parent.parent.parent)), int(match[1])
        else:
            raise HTTPException(422, "请输入数据集目录")
        chunk_name, episode_stem = parquet.parent.name, parquet.stem
        parquet = dataset_file(parquet, root)
        info = json.loads(dataset_file(root / "meta/info.json", root).read_text(encoding="utf-8"))
        export_meta = info.get("wholebody_export") if isinstance(info.get("wholebody_export"), dict) else None
        features = info.get("features") if isinstance(info.get("features"), dict) else None
        profile_name, spec = resolve_spec(profile, config_json, export_meta)
        # Custom / YAML profiles keep an explicit arms_key; pose_source only applies to Wholebody.
        if profile_name != WHOLEBODY_PROFILE_NAME and source != "state":
            source = "state"
        if "fps" not in info:
            raise HTTPException(422, "meta/info.json 缺少频率键：fps")
        fps = float(info["fps"])
        if not np.isfinite(fps) or fps <= 0:
            raise HTTPException(422, "FPS 必须是有限正数")
        video_keys = list(spec.video_keys) if spec.video_keys else [spec.video_key]
        if profile_name == WHOLEBODY_PROFILE_NAME:
            video_keys = recorded_video_keys(features, video_keys)
        elif video_keys[0] != spec.video_key:
            video_keys = [spec.video_key, *[key for key in video_keys if key != spec.video_key]]
        state_key = spec.arms_key
        action_key = spec.action_arms_key
        if source in ("action", "both") and not action_key:
            raise HTTPException(422, "当前类别没有 action 轨迹列（action_arms_key）")
        if source == "state":
            primary_key = state_key
            secondary_key = None
        elif source == "action":
            primary_key = action_key
            secondary_key = None
        else:
            primary_key = state_key
            secondary_key = action_key
        columns = [primary_key, "timestamp", "frame_index"]
        if secondary_key and secondary_key != primary_key:
            columns.append(secondary_key)
        if profile_name == WHOLEBODY_PROFILE_NAME and features is not None:
            unavailable = [key for key in (primary_key, secondary_key) if key and key not in features]
            if unavailable:
                raise HTTPException(422, f"本集未录制位姿列：{', '.join(unavailable)}，请选择已录制的轨迹")
        with pq.ParquetFile(parquet) as reader:
            frames = reader.metadata.num_rows
            if not 1 <= frames <= 100_000:
                raise HTTPException(422, "帧数必须在 1 到 100000 之间")
            missing = set(columns) - set(reader.schema_arrow.names)
            if missing:
                raise HTTPException(422, f"Parquet 缺少配置字段：{', '.join(sorted(missing))}")
            table = reader.read(columns=columns)
        times = np.asarray(table["timestamp"].to_pylist(), dtype=float)
        if times.shape != (frames,) or not np.isfinite(times).all() or not np.allclose(times, np.arange(frames) / fps, rtol=0, atol=1e-5):
            raise HTTPException(422, "timestamp 必须从 0 开始并与 FPS 一致")
        if table["frame_index"].to_pylist() != list(range(frames)):
            raise HTTPException(422, "frame_index 必须从 0 连续编号")
        features = dict(features or {})
        layouts = (export_meta or {}).get("layouts", {})
        for role, key in (("state_pose", state_key), ("action_pose", action_key)):
            layout = layouts.get(role) if isinstance(layouts, dict) else None
            feature = features.get(key, {})
            if isinstance(layout, dict) and isinstance(feature, dict) and not feature.get("names"):
                features[key] = {**feature, "names": layout.get("names")}
        primary = decode_arm_series(
            np.asarray(table[primary_key].to_pylist(), dtype=float),
            spec,
            features.get(primary_key, {}) if isinstance(features.get(primary_key), dict) else {},
            primary_key,
            fps,
        )
        secondary = None
        if secondary_key:
            secondary = decode_arm_series(
                np.asarray(table[secondary_key].to_pylist(), dtype=float),
                spec,
                features.get(secondary_key, {}) if isinstance(features.get(secondary_key), dict) else {},
                secondary_key,
                fps,
            )
        warnings: list[str] = []
        for series, label in ((primary, primary_key), (secondary, secondary_key)):
            if series is None:
                continue
            for side in ("left", "right"):
                axes = series[f"{side}_axes"]
                if axes is not None and (missing := sum(frame is None for frame in axes)):
                    warnings.append(f"{label} {side}: {missing} 帧姿态无效，已隐藏局部坐标轴")
        mapping = source_map(root, number, frames, warnings)
        videos = []
        for key in video_keys:
            rel = f"videos/{chunk_name}/{key}/{episode_stem}.mp4"
            try:
                path = dataset_file(root / rel, root)
            except HTTPException:
                if key == video_keys[0]:
                    raise
                warnings.append(f"缺少相机 {key}，已跳过")
                continue
            stat = path.stat()
            token = secrets.token_urlsafe(24)
            with MEDIA_LOCK:
                MEDIA[token] = (path, root, (stat.st_ino, stat.st_size, stat.st_mtime_ns))
                while len(MEDIA) > 128:
                    MEDIA.popitem(last=False)
            label = key.rsplit(".", 1)[-1]
            videos.append({"key": key, "label": label, "url": f"api/video/{token}"})

        payload = {
            "profile": profile_name,
            "pose_source": source,
            "arms_key": primary_key,
            "point_label": point_label_for(
                source, any(spec.lr_grip_offset), flange=profile_name == WHOLEBODY_PROFILE_NAME,
            ),
            "single_arm": (
                spec.lr_xyz_indices[:3] == spec.lr_xyz_indices[3:]
                and spec.lr_xyz_direction[:3] == spec.lr_xyz_direction[3:]
                and spec.lr_xyz_offset[:3] == spec.lr_xyz_offset[3:]
                and spec.lr_grip_offset[:3] == spec.lr_grip_offset[3:]
            ),
            "episode": number,
            "fps": fps,
            "frames": frames,
            "duration": frames / fps,
            "task": episode_task(root, number),
            "video_url": videos[0]["url"] if videos else None,
            "videos": videos,
            "left": primary["left"],
            "right": primary["right"],
            "left_speed": primary["left_speed"],
            "right_speed": primary["right_speed"],
            "left_grip": primary["left_grip"],
            "right_grip": primary["right_grip"],
            "left_axes": primary["left_axes"],
            "right_axes": primary["right_axes"],
            "source_frames": mapping,
            "warnings": warnings,
        }
        if secondary is not None:
            payload["action_arms_key"] = secondary_key
            payload["left_action"] = secondary["left"]
            payload["right_action"] = secondary["right"]
            payload["left_action_speed"] = secondary["left_speed"]
            payload["right_action_speed"] = secondary["right_speed"]
            payload["left_action_grip"] = secondary["left_grip"]
            payload["right_action_grip"] = secondary["right_grip"]
            payload["left_action_axes"] = secondary["left_axes"]
            payload["right_action_axes"] = secondary["right_axes"]
        return payload
    except (OSError, RuntimeError, UnicodeError, ValueError, KeyError, TypeError, pa.ArrowException) as exc:
        raise HTTPException(422, f"无法按类别 {profile_name} 读取数据：{exc}") from exc


def byte_range(header: str, size: int) -> tuple[int, int]:
    invalid = HTTPException(416, "无效的视频字节区间", headers={"Content-Range": f"bytes */{size}"})
    match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)", header.strip()) if len(header) < 200 else None
    if not match or not any(match.groups()) or size <= 0:
        raise invalid
    first, last = match.groups()
    if not first:
        if int(last) <= 0:
            raise invalid
        return max(0, size - int(last)), size - 1
    start, end = int(first), int(last) if last else size - 1
    if start >= size or end < start:
        raise invalid
    return start, min(end, size - 1)


@app.api_route("/api/video/{token}", methods=["GET", "HEAD"])
def video(request: Request, token: str) -> Response:
    with MEDIA_LOCK:
        item = MEDIA.get(token)
    if item is None:
        raise HTTPException(404, "视频链接失效，请重新加载 episode")
    path, root, fingerprint = item
    try:
        path = dataset_file(path, root)
        stat = path.stat()
    except OSError as exc:
        raise HTTPException(404, "视频无法读取") from exc
    if (stat.st_ino, stat.st_size, stat.st_mtime_ns) != fingerprint:
        raise HTTPException(409, "视频已更新，请重新加载 episode")
    size, start, end, status = stat.st_size, 0, stat.st_size - 1, 200
    etag = f'"{stat.st_mtime_ns:x}-{size:x}"'
    headers = {"Accept-Ranges": "bytes", "ETag": etag, "Cache-Control": "private, no-cache"}
    if request.method != "HEAD" and request.headers.get("range") and request.headers.get("if-range", etag) == etag:
        start, end = byte_range(request.headers["range"], size)
        status = 206
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    headers["Content-Length"] = str(max(0, end - start + 1))
    if request.method == "HEAD":
        return Response(headers=headers, media_type="video/mp4")

    def chunks():
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                block = handle.read(min(1024 * 1024, remaining))
                if not block:
                    break
                remaining -= len(block)
                yield block

    return StreamingResponse(chunks(), status_code=status, headers=headers, media_type="video/mp4")


@app.get("/assets/plotly.min.js")
def plotly_asset() -> FileResponse:
    spec = importlib.util.find_spec("plotly")
    if not spec or not spec.origin:
        raise HTTPException(503, "缺少 plotly，请先安装 plotly。")
    return FileResponse(Path(spec.origin).parent / "package_data/plotly.min.js", media_type="application/javascript")


@app.get("/assets/viewer-core.js")
def viewer_core_asset() -> FileResponse:
    return FileResponse(STATIC_DIR / "viewer-core.js", media_type="application/javascript", headers={"Cache-Control": "no-store"})


@app.get("/assets/viewer.css")
def viewer_style_asset() -> FileResponse:
    return FileResponse(STATIC_DIR / "viewer.css", media_type="text/css", headers={"Cache-Control": "no-store"})


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(HTML_PATH.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


def main() -> None:
    global CONFIG_PATH, DEFAULT_PROFILE
    parser = argparse.ArgumentParser(description="LeRobot TraceLab：同步查看 LeRobot v2.1 轨迹 / 局部坐标轴 / 多路相机 / 速度。")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9090)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="数据集沙盒根目录（默认 TRACELAB_DATA_ROOT 或相邻 wholebody/recorded）；列表 / 加载 / 删除只允许这个树下",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_YAML_CONFIG_PATH if DEFAULT_YAML_CONFIG_PATH.is_file() else None,
        help="可选通用类别 YAML 配置（默认 ee_video_viewer.yaml）",
    )
    parser.add_argument(
        "--profile",
        default=WHOLEBODY_PROFILE_NAME,
        help="默认选中的机器人类别（默认 Wholebody）",
    )
    args = parser.parse_args()
    import uvicorn

    CONFIG_PATH = args.config.expanduser().resolve() if args.config is not None else None
    DEFAULT_PROFILE = args.profile
    data_root = set_data_root(args.data_root)
    print(f"TraceLab http://127.0.0.1:{args.port}  （LAN: http://<host>:{args.port}）")
    print(f"data-root={data_root}")
    print(f"默认数据集提示：{default_dataset_hint()}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
