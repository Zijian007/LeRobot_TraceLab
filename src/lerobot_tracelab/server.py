#!/usr/bin/env python3
"""LeRobot TraceLab — standalone LeRobot v2.1 trajectory, local-axes, and multi-camera server.

Start with::

    python -m lerobot_tracelab --data-root /path/to/datasets --port 9090
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import secrets
from collections import OrderedDict
from pathlib import Path
from threading import Lock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import ValidationError

from lerobot_tracelab.datasets import (
    DEFAULT_DATA_ROOT,
    dataset_fps,
    default_dataset_hint,
    get_data_root,
    list_dataset_episodes,
    list_lerobot_v21_datasets,
    resolve_dataset,
    set_data_root,
    summarize_dataset,
)
from lerobot_tracelab.profiles import (
    DEFAULT_CONFIG_PATH,
    POSE_SOURCES,
    ProfileConfig,
    ProfilesFileConfig,
    apply_dataset_metadata,
    load_profiles,
    normalize_pose_source,
)

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
MEDIA: OrderedDict[str, tuple[Path, Path, tuple[int, int, int]]] = OrderedDict()
MEDIA_LOCK = Lock()

STATIC_DIR = Path(__file__).resolve().parent / "static"
HTML_PATH = STATIC_DIR / "index.html"
CONFIG_PATH: Path = DEFAULT_CONFIG_PATH
DEFAULT_PROFILE: str | None = None

_EPISODE_INDEX_RE = re.compile(r"episode_(\d+)\.parquet$")


def rotation_to_matrix(values: np.ndarray, representation: str) -> np.ndarray:
    """Convert ``(N, 6)`` rot6d or ``(N, 4)`` xyzw quaternions into ``(N, 3, 3)`` rotation matrices."""
    arr = np.asarray(values, dtype=np.float64)
    if representation == "rot6d":
        r1 = arr[:, 0:3]
        r1 = r1 / np.linalg.norm(r1, axis=1, keepdims=True)
        r2 = arr[:, 3:6]
        r2 = r2 - np.sum(r1 * r2, axis=1, keepdims=True) * r1
        r2 = r2 / np.linalg.norm(r2, axis=1, keepdims=True)
        r3 = np.cross(r1, r2)
        return np.stack([r1, r2, r3], axis=-1)
    if representation == "quaternion":
        q = arr / np.linalg.norm(arr, axis=1, keepdims=True)
        x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        return np.stack(
            [
                np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1),
                np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1),
                np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1),
            ],
            axis=-2,
        )
    raise ValueError(f"unsupported rotation representation: {representation}")


def _load_catalog() -> ProfilesFileConfig:
    try:
        return load_profiles(CONFIG_PATH)
    except (OSError, UnicodeError, yaml.YAMLError, ValidationError, ValueError) as exc:
        raise HTTPException(422, f"配置文件 {CONFIG_PATH.name} 错误：{exc}") from exc


def _default_profile_id(catalog: ProfilesFileConfig) -> str:
    if DEFAULT_PROFILE and DEFAULT_PROFILE in catalog.profiles:
        return DEFAULT_PROFILE
    if catalog.default_profile and catalog.default_profile in catalog.profiles:
        return catalog.default_profile
    return next(iter(catalog.profiles))


def rotation_columns(feature: dict, field: str, xyz_columns: tuple[int, int, int], width: int) -> list[int]:
    """Identify quaternion columns from feature names."""
    del field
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
    raise ValueError("缺少可识别的末端姿态列名；请提供 feature.names / pose_names，或将夹爪偏移留空")


def local_axes(
    values: np.ndarray,
    feature: dict,
    field: str,
    xyz_columns: tuple[int, int, int],
    direction: tuple[float, float, float],
    *,
    fallback_names: list[str] | None = None,
) -> list[list[list[float]] | None] | None:
    """Compute local XYZ unit vectors in displayed coordinates; invalid frames stay ``None``."""
    names = feature.get("names")
    if isinstance(names, list) and len(names) == 1 and isinstance(names[0], list):
        names = names[0]
    if names is None and fallback_names is not None and len(fallback_names) == values.shape[1]:
        names = list(fallback_names)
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
        axes[valid] = rotation_to_matrix(rotation[valid], representation).swapaxes(1, 2) * direction
    return [frame.tolist() if usable else None for frame, usable in zip(axes, valid, strict=True)]


def decode_arm_series(
    values: np.ndarray,
    spec: ProfileConfig,
    feature: dict,
    field: str,
    fps: float,
) -> dict[str, list | None]:
    """Decode left/right XYZ trajectories, speeds, optional grippers, and local axes."""
    if values.ndim != 2 or values.shape[1] <= max(spec.lr_xyz_indices):
        raise HTTPException(422, f"{field} 维度不足，无法读取 XYZ 索引 {spec.lr_xyz_indices}")
    xyz = values[:, spec.lr_xyz_indices].copy()
    if any(spec.lr_grip_offset_m):
        for arm in range(2):
            if not any(spec.lr_grip_offset_m[arm * 3 : arm * 3 + 3]):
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
            offset = np.asarray(spec.lr_grip_offset_m[arm * 3 : arm * 3 + 3])
            cross = 2 * np.cross(q[:, :3], offset)
            xyz[:, arm * 3 : arm * 3 + 3] += offset + q[:, 3:4] * cross + np.cross(q[:, :3], cross)
    xyz = xyz * spec.lr_xyz_direction + spec.lr_xyz_offset_m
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
        "left_axes": local_axes(
            values, feature, field, spec.lr_xyz_indices[:3], spec.lr_xyz_direction[:3], fallback_names=spec.pose_names
        ),
        "right_axes": local_axes(
            values, feature, field, spec.lr_xyz_indices[3:], spec.lr_xyz_direction[3:], fallback_names=spec.pose_names
        ),
    }


def point_label_for(
    pose_source: str,
    tool_point: bool,
    *,
    frame_label: str = "局部",
    supports_pose_source: bool = False,
) -> str:
    base = "工具点" if tool_point else (frame_label if frame_label != "局部" else "EE")
    if not supports_pose_source:
        return base
    if pose_source == "action":
        return f"{base} · action"
    if pose_source == "both":
        return f"{base} · state+action"
    return f"{base} · state"


@app.get("/api/profiles")
def profiles() -> dict:
    catalog = _load_catalog()
    default_id = _default_profile_id(catalog)
    return {
        "default_profile": default_id,
        "default_dataset_path": default_dataset_hint(),
        "default_pose_source": "state",
        "pose_sources": [{"id": name, "label": name.capitalize() if name != "both" else "Both"} for name in POSE_SOURCES],
        "profiles": [
            {
                "id": pid,
                "label": cfg.display_label(pid),
                "supports_pose_source": cfg.supports_pose_source,
                "frame_label": cfg.frame_label,
            }
            for pid, cfg in catalog.profiles.items()
        ],
    }


@app.get("/api/scenes")
def scenes() -> dict:
    """List LeRobot v2.1 datasets under ``--data-root``."""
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
        "overview": summarize_dataset(rows, fps=dataset_fps(root)),
    }


@app.delete("/api/episode")
def delete_episode(
    dataset_path: str = Query(..., min_length=1, max_length=4096),
    episode_index: int = Query(..., ge=0, le=999999),
) -> dict:
    """Hard-delete one episode and renumber subsequent episodes in LeRobot v2.1."""
    root = _http_dataset(dataset_path)
    try:
        from lerobot_tracelab.delete_v21 import (
            DeleteEpisodeError,
            delete_episode_v21,
        )

        result = delete_episode_v21(root, episode_index)
    except DeleteEpisodeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, f"删除失败：{exc}") from exc
    with MEDIA_LOCK:
        MEDIA.clear()
    return result


@app.api_route("/api/profile-config", methods=["GET", "POST"])
def profile_config(
    request: Request,
    profile: str | None = Query(None, min_length=1, max_length=128),
    update: dict | None = Body(None),
) -> dict:
    catalog = _load_catalog()
    target = profile or _default_profile_id(catalog)
    if request.method == "GET":
        if target not in catalog.profiles:
            raise HTTPException(404, f"未知类别：{target}")
        return catalog.profiles[target].model_dump()
    if update is None:
        raise HTTPException(422, "缺少配置内容")
    try:
        validated = ProfileConfig.model_validate(update)
    except ValidationError as exc:
        raise HTTPException(422, f"配置错误：{exc}") from exc
    try:
        raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raw = {"schema_version": "1", "profiles": {}}
        raw_profiles = raw.setdefault("profiles", {})
        entry = validated.model_dump(exclude_defaults=True)
        for required_key in ("video_key", "arms_key", "lr_xyz_indices", "lr_xyz_direction"):
            value = getattr(validated, required_key)
            entry[required_key] = list(value) if isinstance(value, tuple) else value
        for tuple_key in ("lr_xyz_offset_m", "lr_grip_offset_m", "lr_grip_indices"):
            if tuple_key in entry and isinstance(entry[tuple_key], tuple):
                entry[tuple_key] = list(entry[tuple_key])
        raw_profiles[target] = entry
        CONFIG_PATH.write_text(
            yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
    except (OSError, yaml.YAMLError) as exc:
        raise HTTPException(500, f"写入配置失败：{exc}") from exc
    return validated.model_dump()


def dataset_file(path: Path, root: Path) -> Path:
    root, resolved = root.resolve(), path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise HTTPException(400, "文件路径超出了数据集目录") from exc
    if not resolved.is_file():
        raise HTTPException(404, f"找不到 {path.name}")
    return resolved


def read_dataset_info(root: Path) -> dict:
    path = root / "meta/info.json"
    if not path.is_file():
        return {}
    try:
        info = json.loads(dataset_file(path, root).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise HTTPException(422, f"无法读取 meta/info.json：{exc}") from exc
    return info if isinstance(info, dict) else {}


def format_template(template: str, root: Path, **values: object) -> Path:
    try:
        return dataset_file(root / template.format(**values), root)
    except (KeyError, ValueError) as exc:
        raise HTTPException(422, f"数据集路径模板无法解析：{template}") from exc


def find_episode(root: Path, episode_index: int, video_key: str, info: dict) -> tuple[Path, Path]:
    chunk = episode_index // int(info.get("chunks_size", 1000))
    if info.get("data_path") and info.get("video_path"):
        return (
            format_template(info["data_path"], root, episode_chunk=chunk, chunk_index=chunk, episode_index=episode_index),
            format_template(
                info["video_path"],
                root,
                episode_chunk=chunk,
                chunk_index=chunk,
                episode_index=episode_index,
                video_key=video_key,
            ),
        )
    stem = f"episode_{episode_index:06d}"
    return (
        dataset_file(root / f"data/chunk-{chunk:03d}/{stem}.parquet", root),
        dataset_file(root / f"videos/chunk-{chunk:03d}/{video_key}/{stem}.mp4", root),
    )


def find_episode_parquet(root: Path, episode_index: int, info: dict) -> Path:
    chunk = episode_index // int(info.get("chunks_size", 1000))
    if info.get("data_path"):
        return format_template(info["data_path"], root, episode_chunk=chunk, chunk_index=chunk, episode_index=episode_index)
    return dataset_file(root / f"data/chunk-{chunk:03d}/episode_{episode_index:06d}.parquet", root)


def find_episode_video(root: Path, episode_index: int, video_key: str, info: dict) -> Path | None:
    chunk = episode_index // int(info.get("chunks_size", 1000))
    if info.get("video_path"):
        try:
            candidate = root / info["video_path"].format(
                episode_chunk=chunk, chunk_index=chunk, episode_index=episode_index, video_key=video_key
            )
        except (KeyError, ValueError):
            return None
    else:
        candidate = root / f"videos/chunk-{chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    try:
        return dataset_file(candidate, root)
    except HTTPException:
        return None


def register_video(path: Path, root: Path) -> str:
    stat = path.stat()
    fingerprint = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    token = secrets.token_urlsafe(18)
    with MEDIA_LOCK:
        MEDIA[token] = (path, root, fingerprint)
        while len(MEDIA) > 128:
            MEDIA.popitem(last=False)
    return f"api/video/{token}"


def camera_label(video_key: str) -> str:
    short = video_key.removeprefix("observation.images.").removeprefix("video.")
    return {
        "head_color": "头",
        "hand_left_color": "左腕",
        "hand_right_color": "右腕",
    }.get(short, short)


def episode_task_text(root: Path, episode_index: int) -> str | None:
    path = root / "meta" / "episodes.jsonl"
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                row = json.loads(text)
                if int(row.get("episode_index", -1)) != episode_index:
                    continue
                tasks = row.get("tasks")
                if isinstance(tasks, list) and tasks:
                    return str(tasks[0])
                if isinstance(tasks, str) and tasks:
                    return tasks
    except (OSError, ValueError, TypeError):
        return None
    return None


def resolve_profile_spec(profile: str | None, config_json: str | None) -> tuple[str, ProfileConfig]:
    if profile == "__custom__":
        if not config_json:
            raise HTTPException(422, "请先点击「编辑配置」并保存自定义配置")
        try:
            return "__custom__", ProfileConfig.model_validate(json.loads(config_json))
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise HTTPException(422, f"自定义配置错误：{exc}") from exc
    catalog = _load_catalog()
    name = profile or _default_profile_id(catalog)
    if name not in catalog.profiles:
        raise HTTPException(404, f"未知类别：{name}")
    return name, catalog.profiles[name]


def _read_matrix(table: pa.Table, key: str) -> np.ndarray:
    if key not in table.column_names:
        raise HTTPException(422, f"缺少列 {key}，可用列：{', '.join(table.column_names)}")
    try:
        return np.asarray(table[key].to_pylist(), dtype=np.float64)
    except ValueError as exc:
        raise HTTPException(422, f"无法解析位姿列 {key}：{exc}") from exc


def _feature_with_layout(features: dict, field: str, layout_names: dict[str, list[str]]) -> dict:
    raw = features.get(field)
    feature = dict(raw) if isinstance(raw, dict) else {}
    if field in layout_names:
        feature["names"] = layout_names[field]
    return feature


def _missing_axes_warnings(series: dict[str, list | None], *, prefix: str) -> list[str]:
    warnings: list[str] = []
    for arm, label in (("left", "左臂"), ("right", "右臂")):
        axes = series.get(f"{arm}_axes")
        if axes is None:
            continue
        missing = sum(frame is None for frame in axes)
        if missing:
            warnings.append(f"{prefix}{label}有 {missing} 帧姿态无效，已隐藏该帧坐标轴")
    return warnings


@app.get("/api/episode")
def episode(
    dataset_path: str = Query(..., min_length=1, max_length=4096),
    episode_index: int = Query(..., ge=0, le=999999),
    profile: str | None = Query(None, min_length=1, max_length=128),
    pose_source: str | None = Query(None, max_length=32),
    config_json: str | None = Query(None, max_length=8192),
) -> dict:
    try:
        root = _http_dataset(dataset_path)
        profile_name, base_spec = resolve_profile_spec(profile, config_json)
        try:
            source = normalize_pose_source(pose_source)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

        info = read_dataset_info(root)
        spec, video_keys, layout_names = apply_dataset_metadata(base_spec, info)

        if source != "state" and not spec.supports_pose_source:
            raise HTTPException(422, f"类别 {profile_name} 未配置 action_arms_key，仅支持 State 轨迹")

        warnings: list[str] = []
        videos: list[dict[str, str]] = []
        features = info.get("features") if isinstance(info.get("features"), dict) else None
        allow_no_video = spec.auto_detect_meta and features is not None and not video_keys

        if allow_no_video:
            parquet_path = find_episode_parquet(root, episode_index, info)
            video_url: str | None = None
        else:
            primary_key = video_keys[0] if video_keys else spec.video_key
            parquet_path, primary_video = find_episode(root, episode_index, primary_key, info)
            video_url = register_video(primary_video, root)
            videos.append({"key": primary_key, "label": camera_label(primary_key), "url": video_url})
            for extra_key in video_keys[1:]:
                extra_path = find_episode_video(root, episode_index, extra_key, info)
                if extra_path is not None:
                    videos.append(
                        {"key": extra_key, "label": camera_label(extra_key), "url": register_video(extra_path, root)}
                    )
                else:
                    warnings.append(f"缺少视频 {extra_key}，仅显示已找到的相机")

        primary_field = spec.action_arms_key if source == "action" and spec.action_arms_key else spec.arms_key
        extra_action_field = spec.action_arms_key if source == "both" else None
        requested_cols = ["timestamp", "frame_index", primary_field]
        if extra_action_field and extra_action_field not in requested_cols:
            requested_cols.append(extra_action_field)

        schema_names = set(pq.read_schema(parquet_path).names)
        missing_cols = [col for col in requested_cols if col not in schema_names]
        if missing_cols:
            raise HTTPException(
                422,
                f"缺少列 {', '.join(missing_cols)}，可用列：{', '.join(sorted(schema_names))}",
            )
        table = pq.read_table(parquet_path, columns=requested_cols)
        if table.num_rows == 0:
            raise HTTPException(422, "parquet 文件为空")

        timestamps = np.asarray(table["timestamp"].to_numpy(zero_copy_only=False), dtype=np.float64)
        frame_indices = np.asarray(table["frame_index"].to_numpy(zero_copy_only=False), dtype=np.int64)
        if not np.isfinite(timestamps).all():
            raise HTTPException(422, "timestamp 包含 NaN/Inf")
        if len(timestamps) > 1 and np.any(np.diff(timestamps) < 0):
            warnings.append("timestamp 非单调递增，已按原帧序加载")

        info_fps = info.get("fps")
        if isinstance(info_fps, (int, float)) and info_fps > 0:
            fps = float(info_fps)
        elif len(timestamps) > 1 and timestamps[-1] > timestamps[0]:
            fps = float((len(timestamps) - 1) / (timestamps[-1] - timestamps[0]))
        else:
            fps = 30.0

        features_dict = features or {}
        primary_values = _read_matrix(table, primary_field)
        primary_feature = _feature_with_layout(features_dict, primary_field, layout_names)
        primary_series = decode_arm_series(primary_values, spec, primary_feature, primary_field, fps)
        warnings.extend(_missing_axes_warnings(primary_series, prefix="state " if source == "both" else ""))

        # Include the final frame's 1/fps interval so N uniform frames match N/fps video duration.
        if len(timestamps) > 1 and timestamps[-1] > timestamps[0]:
            duration = float(timestamps[-1] - timestamps[0]) + 1.0 / fps
        else:
            duration = len(timestamps) / fps

        single_arm = spec.lr_xyz_indices[:3] == spec.lr_xyz_indices[3:]
        payload: dict[str, object] = {
            "profile": profile_name,
            "frame_label": spec.frame_label,
            "pose_source": source,
            "episode": episode_index,
            "frames": int(table.num_rows),
            "fps": fps,
            "duration": duration,
            "timestamps": (timestamps - timestamps[0]).tolist(),
            "frame_indices": frame_indices.tolist(),
            "video_url": video_url,
            "videos": videos,
            "task": episode_task_text(root, episode_index),
            "single_arm": single_arm,
            "point_label": point_label_for(
                source,
                any(spec.lr_grip_offset_m),
                frame_label=spec.frame_label,
                supports_pose_source=spec.supports_pose_source,
            ),
            "warnings": warnings,
            **primary_series,
        }

        if extra_action_field is not None:
            action_values = _read_matrix(table, extra_action_field)
            action_feature = _feature_with_layout(features_dict, extra_action_field, layout_names)
            action_series = decode_arm_series(action_values, spec, action_feature, extra_action_field, fps)
            warnings.extend(_missing_axes_warnings(action_series, prefix="action "))
            payload.update(
                {
                    "left_action": action_series["left"],
                    "right_action": action_series["right"],
                    "left_action_speed": action_series["left_speed"],
                    "right_action_speed": action_series["right_speed"],
                    "left_action_grip": action_series["left_grip"],
                    "right_action_grip": action_series["right_grip"],
                    "left_action_axes": action_series["left_axes"],
                    "right_action_axes": action_series["right_axes"],
                }
            )
        return payload
    except HTTPException:
        raise
    except (pa.ArrowException, ValueError, OSError) as exc:
        raise HTTPException(422, f"加载 episode 失败：{exc}") from exc


def byte_range(header: str, size: int) -> tuple[int, int]:
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if not match or not any(match.groups()) or size <= 0:
        raise HTTPException(416, headers={"Content-Range": f"bytes */{size}"})
    start_s, end_s = match.groups()
    if start_s == "":
        length = int(end_s)
        if length <= 0:
            raise HTTPException(416, headers={"Content-Range": f"bytes */{size}"})
        return max(0, size - length), size - 1
    start = int(start_s)
    end = size - 1 if end_s == "" else min(int(end_s), size - 1)
    if start >= size or start > end:
        raise HTTPException(416, headers={"Content-Range": f"bytes */{size}"})
    return start, end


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
        help="数据集沙盒根目录（默认当前目录）；列表 / 加载 / 删除只允许这个树下",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="字段映射 YAML 配置（默认 profiles.yaml）",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="默认选中的机器人类别（默认取配置文件中的 default_profile）",
    )
    args = parser.parse_args()
    import uvicorn

    CONFIG_PATH = args.config.expanduser().resolve()
    DEFAULT_PROFILE = args.profile
    data_root = set_data_root(args.data_root)
    print(f"TraceLab http://127.0.0.1:{args.port}  （LAN: http://<host>:{args.port}）")
    print(f"data-root={data_root}  config={CONFIG_PATH}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
