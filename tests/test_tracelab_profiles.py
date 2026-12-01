"""TraceLab profiles: Wholebody contract/export keys and YAML generic profiles."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lerobot_tracelab.profiles import (
    DEFAULT_YAML_CONFIG_PATH,
    POSE_SOURCES,
    WHOLEBODY_PROFILE_NAME,
    dataset_fps,
    default_dataset_hint,
    g2_pose_constants,
    list_dataset_episodes,
    list_lerobot_v21_datasets,
    normalize_pose_source,
    profile_from_export_meta,
    resolve_dataset,
    summarize_dataset,
    wholebody_profile,
)


class TraceLabProfileTests(unittest.TestCase):
    def test_wholebody_profile_matches_g2_contract(self) -> None:
        state_pose, action_pose, _pose_dim, pose_names = g2_pose_constants()
        spec = wholebody_profile()
        self.assertEqual(spec["arms_key"], state_pose)
        self.assertEqual(spec["action_arms_key"], action_pose)
        self.assertEqual(spec["video_key"], spec["video_keys"][0])
        self.assertEqual(
            [pose_names[i] for i in spec["lr_xyz_indices"]],
            ["left_x", "left_y", "left_z", "right_x", "right_y", "right_z"],
        )
        self.assertEqual(spec["lr_xyz_direction"], (1, 1, 1, 1, 1, 1))
        self.assertEqual(
            [pose_names[i] for i in spec["lr_grip_indices"]],
            ["left_gripper", "right_gripper"],
        )

    def test_recorded_video_keys_use_features_even_without_cameras(self) -> None:
        from lerobot_tracelab.server import _recorded_video_keys

        head, left, right = wholebody_profile()["video_keys"]
        self.assertEqual(_recorded_video_keys({}, (head, left, right)), ())
        self.assertEqual(
            _recorded_video_keys({head: {"dtype": "video"}, right: {"dtype": "video"}}, (head, left, right)),
            (head, right),
        )

    def test_normalize_pose_source(self) -> None:
        self.assertEqual(normalize_pose_source(None), "state")
        self.assertEqual(normalize_pose_source("ACTION"), "action")
        self.assertEqual(POSE_SOURCES, ("state", "action", "both"))
        with self.assertRaises(ValueError):
            normalize_pose_source("joint")

    def test_profile_name_and_dataset_hint(self) -> None:
        self.assertEqual(WHOLEBODY_PROFILE_NAME, "Wholebody")
        with tempfile.TemporaryDirectory() as tmp:
            hint = default_dataset_hint(root=Path(tmp) / "recorded")
            self.assertTrue(hint.endswith("lerobot_v21"))
            self.assertIn("recorded/", hint.replace("\\", "/"))

    def test_list_lerobot_v21_datasets_shape(self) -> None:
        rows = list_lerobot_v21_datasets()
        self.assertIsInstance(rows, list)
        for row in rows:
            self.assertIn(row["channel"], ("vr", "gello", "sim"))
            self.assertTrue(row["scene"])
            self.assertTrue(str(row["path"]).endswith("lerobot_v21"))
            self.assertGreaterEqual(int(row["episodes"]), 0)
            self.assertIn(row["scene"], row["label"])

    def test_picker_only_lists_current_scene_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for layout in ("scene", "scene/task"):
                meta = root / "recorded" / "vr" / layout / "lerobot_v21" / "meta"
                meta.mkdir(parents=True)
                (meta / "info.json").write_text("{}", encoding="utf-8")
            rows = list_lerobot_v21_datasets(root=root / "recorded")
            self.assertEqual([row["scene"] for row in rows], ["scene"])

    def test_list_dataset_episodes_matches_scene_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "recorded"
            ds = root / "vr" / "demo" / "lerobot_v21"
            meta = ds / "meta"
            meta.mkdir(parents=True)
            (meta / "info.json").write_text('{"fps": 30}', encoding="utf-8")
            (meta / "episodes.jsonl").write_text(
                '{"episode_index": 0, "tasks": ["pick"], "length": 10}\n'
                '{"episode_index": 1, "tasks": ["place"], "length": 15}\n',
                encoding="utf-8",
            )
            scenes = list_lerobot_v21_datasets(root=root)
            self.assertEqual(len(scenes), 1)
            episodes = list_dataset_episodes(Path(scenes[0]["path"]))
            self.assertEqual(len(episodes), int(scenes[0]["episodes"]))
            self.assertEqual(episodes[0]["episode_index"], 0)
            self.assertEqual(episodes[0]["task"], "pick")

    def test_summarize_dataset_counts_outcomes_tasks_and_duration(self) -> None:
        overview = summarize_dataset(
            [
                {"episode_index": 0, "task": "yellow", "task_id": "1", "length": 30, "outcome": "success"},
                {"episode_index": 1, "task": "blue", "task_id": "2", "length": 90, "outcome": "success"},
                {"episode_index": 2, "task": "yellow", "task_id": "1", "length": 60, "outcome": "failure"},
                {"episode_index": 3, "task": None, "task_id": None, "length": None, "outcome": None},
            ],
            fps=30.0,
        )
        self.assertEqual(overview["episodes"], 4)
        self.assertEqual(overview["outcomes"], {"success": 2, "failure": 1})
        self.assertEqual(overview["outcome_frames"], {"success": 120, "failure": 60})
        self.assertEqual(overview["outcome_duration_s"], {"success": 4.0, "failure": 2.0})
        self.assertEqual(overview["unlabeled"], 1)
        self.assertEqual(overview["total_frames"], 180)
        self.assertEqual(overview["missing_length"], 1)
        self.assertEqual(overview["fps"], 30.0)
        self.assertEqual(overview["duration_s"], 6.0)
        self.assertEqual(
            [(row["task_id"], row["episodes"], row["frames"]) for row in overview["tasks"]],
            [("1", 2, 90), ("2", 1, 90), (None, 1, 0)],
        )

    def test_dataset_fps_reads_info_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = root / "meta"
            meta.mkdir()
            (meta / "info.json").write_text('{"fps": 30}', encoding="utf-8")
            self.assertEqual(dataset_fps(root), 30.0)
            (meta / "info.json").write_text('{"fps": 0}', encoding="utf-8")
            self.assertIsNone(dataset_fps(root))

    def test_export_meta_overrides_keys(self) -> None:
        state_pose, action_pose, _pose_dim, _pose_names = g2_pose_constants()
        default_spec = wholebody_profile()
        spec = profile_from_export_meta(
            {
                "keys": {
                    "state_pose": state_pose,
                    "action_pose": action_pose,
                    "head": default_spec["video_keys"][0],
                    "left_wrist": default_spec["video_keys"][1],
                    "right_wrist": default_spec["video_keys"][2],
                },
            }
        )
        self.assertEqual(spec["arms_key"], state_pose)
        self.assertEqual(spec["action_arms_key"], action_pose)
        self.assertEqual(spec["video_keys"], default_spec["video_keys"])
        renamed = profile_from_export_meta(
            {"keys": {"state_pose": "observation.state_pose", "action_pose": "observation.action_pose"}}
        )
        self.assertEqual(renamed["arms_key"], "observation.state_pose")
        self.assertEqual(renamed["action_arms_key"], "observation.action_pose")

    def test_data_root_lists_a_flat_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "usb_set"
            meta = dataset / "meta"
            meta.mkdir(parents=True)
            (meta / "info.json").write_text("{}", encoding="utf-8")
            rows = list_lerobot_v21_datasets(root=dataset)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["path"], str(dataset.resolve()))
            self.assertEqual(resolve_dataset(str(dataset), root=dataset), dataset.resolve())
            outside = Path(tmp) / "other" / "lerobot_v21"
            (outside / "meta").mkdir(parents=True)
            (outside / "meta" / "info.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(PermissionError):
                resolve_dataset(str(outside), root=dataset)

    def test_package_import_does_not_need_fastapi(self) -> None:
        import lerobot_tracelab

        self.assertEqual(lerobot_tracelab.WHOLEBODY_PROFILE_NAME, "Wholebody")


def test_tracelab_reads_trajectories_without_any_camera(tmp_path, monkeypatch):
    client_class = pytest.importorskip("fastapi.testclient").TestClient
    from lerobot_tracelab import profiles as viewer_profiles
    from lerobot_tracelab import server

    state_pose, action_pose, pose_dim, pose_names = g2_pose_constants()
    monkeypatch.setattr(viewer_profiles, "_DATA_ROOT", tmp_path)
    root = tmp_path / "dataset"
    meta = root / "meta"
    data = root / "data" / "chunk-000"
    meta.mkdir(parents=True)
    data.mkdir(parents=True)
    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "fps": 30,
                "features": {action_pose: {"dtype": "float32", "names": list(pose_names)}},
                "wholebody_export": {
                    "keys": {
                        "head": "observation.images.head_color",
                        "left_wrist": "observation.images.hand_left_color",
                        "right_wrist": "observation.images.hand_right_color",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    pq.write_table(
        pa.table(
            {
                "timestamp": [0.0],
                "frame_index": [0],
                action_pose: [[0.0] * pose_dim],
            }
        ),
        data / "episode_000000.parquet",
    )
    params = {"dataset_path": str(root), "episode_index": 0}
    with client_class(server.app) as client:
        absent = client.get("/api/episode", params=params)
        assert absent.status_code == 422
        assert state_pose in absent.json()["detail"]
        response = client.get("/api/episode", params={**params, "pose_source": "action"})
    assert response.status_code == 200, response.text
    assert response.json()["videos"] == []
    assert response.json()["video_url"] is None


def test_yaml_profiles_and_wholebody_coexist(tmp_path, monkeypatch):
    client_class = pytest.importorskip("fastapi.testclient").TestClient
    from lerobot_tracelab import profiles as viewer_profiles
    from lerobot_tracelab import server

    assert DEFAULT_YAML_CONFIG_PATH.is_file()
    monkeypatch.setattr(viewer_profiles, "_DATA_ROOT", tmp_path)
    monkeypatch.setattr(server, "CONFIG_PATH", DEFAULT_YAML_CONFIG_PATH)

    root = tmp_path / "h01_dataset"
    meta = root / "meta"
    data = root / "data" / "chunk-000"
    video_dir = root / "videos" / "chunk-000" / "observation.images.cam_fisheye_front"
    meta.mkdir(parents=True)
    data.mkdir(parents=True)
    video_dir.mkdir(parents=True)
    (video_dir / "episode_000000.mp4").write_bytes(b"fake mp4")
    (meta / "info.json").write_text(json.dumps({"codebase_version": "v2.1", "fps": 30, "features": {}}))
    pq.write_table(
        pa.table(
            {
                "timestamp": [0.0, 1 / 30],
                "frame_index": [0, 1],
                "observation.state_endpose_quat": [
                    [1.0, 2.0, 3.0, 0, 0, 0, 1, 0, 4.0, 5.0, 6.0, 0, 0, 0, 1, 0],
                    [1.5, 2.5, 3.5, 0, 0, 0, 1, 0, 4.5, 5.5, 6.5, 0, 0, 0, 1, 0],
                ],
            }
        ),
        data / "episode_000000.parquet",
    )

    with client_class(server.app) as client:
        profiles_resp = client.get("/api/profiles")
        assert profiles_resp.status_code == 200
        ids = [p["id"] for p in profiles_resp.json()["profiles"]]
        assert WHOLEBODY_PROFILE_NAME in ids
        assert "H01" in ids
        assert "RoboDojo" in ids

        # Wholebody config stays read-only via POST /api/profile-config.
        readonly = client.post(
            "/api/profile-config",
            params={"profile": WHOLEBODY_PROFILE_NAME},
            json={
                "video_key": "observation.images.head_color",
                "arms_key": "state.pose",
                "lr_xyz_indices": [0, 1, 2, 10, 11, 12],
                "lr_xyz_direction": [1, 1, 1, 1, 1, 1],
            },
        )
        assert readonly.status_code == 403

        # Generic YAML profile (H01 flips X and Y).
        ep = client.get(
            "/api/episode",
            params={"dataset_path": str(root), "episode_index": 0, "profile": "H01"},
        )
        assert ep.status_code == 200, ep.text
        payload = ep.json()
        assert payload["profile"] == "H01"
        assert payload["left"][0] == [-1.0, -2.0, 3.0]
        assert payload["right"][0] == [-4.0, -5.0, 6.0]
