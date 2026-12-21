"""Tests for unified profiles.yaml, generic dataset discovery, and capability-driven API."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lerobot_tracelab.datasets import (
    dataset_fps,
    default_dataset_hint,
    list_dataset_episodes,
    list_lerobot_v21_datasets,
    resolve_dataset,
    summarize_dataset,
)
from lerobot_tracelab.profiles import (
    DEFAULT_CONFIG_PATH,
    POSE_SOURCES,
    apply_dataset_metadata,
    load_profiles,
    normalize_pose_source,
)


class TraceLabProfilesAndDatasetsTests(unittest.TestCase):
    def test_default_yaml_loads_g2_and_generic_profiles(self) -> None:
        assert DEFAULT_CONFIG_PATH.is_file()
        catalog = load_profiles(DEFAULT_CONFIG_PATH)
        self.assertEqual(catalog.default_profile, "g2")
        g2 = catalog.profiles["g2"]
        self.assertTrue(g2.auto_detect_meta)
        self.assertTrue(g2.supports_pose_source)
        self.assertEqual(g2.frame_label, "法兰")
        self.assertEqual(g2.arms_key, "state.pose")
        self.assertEqual(g2.action_arms_key, "action.pose")
        self.assertEqual(g2.lr_xyz_indices, (0, 1, 2, 10, 11, 12))
        self.assertEqual(g2.lr_grip_indices, (9, 19))
        self.assertIsNotNone(g2.pose_names)
        assert g2.pose_names is not None
        self.assertEqual(
            [g2.pose_names[i] for i in g2.lr_xyz_indices],
            ["left_x", "left_y", "left_z", "right_x", "right_y", "right_z"],
        )

    def test_normalize_pose_source(self) -> None:
        self.assertEqual(normalize_pose_source(None), "state")
        self.assertEqual(normalize_pose_source("ACTION"), "action")
        self.assertEqual(POSE_SOURCES, ("state", "action", "both"))
        with self.assertRaises(ValueError):
            normalize_pose_source("joint")

    def test_apply_dataset_metadata_overrides_keys_and_filters_videos(self) -> None:
        g2 = load_profiles().profiles["g2"]
        effective, videos, layouts = apply_dataset_metadata(
            g2,
            {
                "features": {
                    "observation.images.head_color": {"dtype": "video"},
                    "observation.images.hand_right_color": {"dtype": "video"},
                },
                "wholebody_export": {
                    "keys": {
                        "state_pose": "obs.measured",
                        "action_pose": "obs.commanded",
                        "head": "observation.images.head_color",
                        "left_wrist": "observation.images.hand_left_color",
                        "right_wrist": "observation.images.hand_right_color",
                    }
                },
            },
        )
        self.assertEqual(effective.arms_key, "obs.measured")
        self.assertEqual(effective.action_arms_key, "obs.commanded")
        self.assertEqual(
            videos,
            ["observation.images.head_color", "observation.images.hand_right_color"],
        )
        self.assertEqual(layouts, {})

    def test_generic_recursive_dataset_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Supports nested channel/scene/lerobot_v21 AND arbitrary flat datasets simultaneously.
            nested = root / "vr" / "drink" / "lerobot_v21"
            flat = root / "my_dataset"
            hidden = root / ".hidden" / "ignored"
            for ds in (nested, flat, hidden):
                (ds / "meta").mkdir(parents=True)
                (ds / "meta" / "info.json").write_text("{}", encoding="utf-8")
            rows = list_lerobot_v21_datasets(root=root)
            labels = [row["label"] for row in rows]
            self.assertEqual(labels, ["my_dataset", "vr / drink"])
            self.assertEqual(default_dataset_hint(root=root), str(flat.resolve()))

    def test_flat_root_and_sandbox_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "usb_set"
            (dataset / "meta").mkdir(parents=True)
            (dataset / "meta" / "info.json").write_text("{}", encoding="utf-8")
            rows = list_lerobot_v21_datasets(root=dataset)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["label"], "usb_set")
            self.assertEqual(resolve_dataset(str(dataset), root=dataset), dataset.resolve())

            outside = Path(tmp) / "other"
            (outside / "meta").mkdir(parents=True)
            (outside / "meta" / "info.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(PermissionError):
                resolve_dataset(str(outside), root=dataset)

    def test_list_dataset_episodes_and_overview(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "demo"
            meta = ds / "meta"
            meta.mkdir(parents=True)
            (meta / "info.json").write_text('{"fps": 30}', encoding="utf-8")
            (meta / "episodes.jsonl").write_text(
                '{"episode_index": 0, "tasks": ["pick"], "length": 30, "outcome": "success", "task_id": "1"}\n'
                '{"episode_index": 1, "tasks": ["place"], "length": 60, "outcome": "failure", "task_id": "2"}\n',
                encoding="utf-8",
            )
            episodes = list_dataset_episodes(ds)
            self.assertEqual(len(episodes), 2)
            self.assertEqual(dataset_fps(ds), 30.0)
            overview = summarize_dataset(episodes, fps=30.0)
            self.assertEqual(overview["episodes"], 2)
            self.assertEqual(overview["total_frames"], 90)
            self.assertEqual(overview["duration_s"], 3.0)
            self.assertEqual(overview["outcomes"], {"success": 1, "failure": 1})

    def test_package_import_does_not_need_fastapi(self) -> None:
        import lerobot_tracelab

        self.assertEqual(lerobot_tracelab.POSE_SOURCES, ("state", "action", "both"))


def test_camera_less_dataset_with_auto_detect_meta(tmp_path, monkeypatch):
    client_class = pytest.importorskip("fastapi.testclient").TestClient
    from lerobot_tracelab import datasets, server

    g2 = load_profiles().profiles["g2"]
    assert g2.pose_names is not None
    monkeypatch.setattr(datasets, "_DATA_ROOT", tmp_path)
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "fps": 30,
                "features": {"action.pose": {"dtype": "float32", "names": g2.pose_names}},
            }
        ),
        encoding="utf-8",
    )
    pq.write_table(
        pa.table({"timestamp": [0.0], "frame_index": [0], "action.pose": [[0.0] * len(g2.pose_names)]}),
        root / "data" / "chunk-000" / "episode_000000.parquet",
    )
    params = {"dataset_path": str(root), "episode_index": 0, "profile": "g2"}
    with client_class(server.app) as client:
        absent = client.get("/api/episode", params=params)
        assert absent.status_code == 422
        assert "state.pose" in absent.json()["detail"]
        response = client.get("/api/episode", params={**params, "pose_source": "action"})
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["videos"] == []
    assert payload["video_url"] is None
    assert payload["frame_label"] == "法兰"


def test_profiles_api_and_custom_yaml_profile(tmp_path, monkeypatch):
    client_class = pytest.importorskip("fastapi.testclient").TestClient
    from lerobot_tracelab import datasets, server

    custom_yaml = tmp_path / "profiles.yaml"
    custom_yaml.write_text(
        DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
        + "\n  demo_arm:\n"
        + '    label: "DemoArm"\n'
        + "    video_key: observation.images.cam_front\n"
        + "    arms_key: observation.state\n"
        + "    lr_xyz_indices: [0, 1, 2, 3, 4, 5]\n"
        + "    lr_xyz_direction: [-1, -1, 1, -1, -1, 1]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(datasets, "_DATA_ROOT", tmp_path)
    monkeypatch.setattr(server, "CONFIG_PATH", custom_yaml)

    root = tmp_path / "demo_dataset"
    (root / "meta").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    video_dir = root / "videos" / "chunk-000" / "observation.images.cam_front"
    video_dir.mkdir(parents=True)
    (video_dir / "episode_000000.mp4").write_bytes(b"fake mp4")
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v2.1", "fps": 30, "features": {}}))
    pq.write_table(
        pa.table(
            {
                "timestamp": [0.0, 1 / 30],
                "frame_index": [0, 1],
                "observation.state": [
                    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                    [1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
                ],
            }
        ),
        root / "data" / "chunk-000" / "episode_000000.parquet",
    )

    with client_class(server.app) as client:
        profiles_resp = client.get("/api/profiles")
        assert profiles_resp.status_code == 200
        by_id = {p["id"]: p for p in profiles_resp.json()["profiles"]}
        assert by_id["g2"]["supports_pose_source"] is True
        assert by_id["g2"]["frame_label"] == "法兰"
        assert by_id["demo_arm"]["supports_pose_source"] is False
        assert by_id["demo_arm"]["frame_label"] == "局部"

        # Profile without action_arms_key rejects action pose_source cleanly.
        rejected = client.get(
            "/api/episode",
            params={"dataset_path": str(root), "episode_index": 0, "profile": "demo_arm", "pose_source": "action"},
        )
        assert rejected.status_code == 422

        ep = client.get(
            "/api/episode",
            params={"dataset_path": str(root), "episode_index": 0, "profile": "demo_arm"},
        )
        assert ep.status_code == 200, ep.text
        payload = ep.json()
        assert payload["profile"] == "demo_arm"
        assert payload["frame_label"] == "局部"
        assert payload["point_label"] == "EE"
        assert payload["left"][0] == [-1.0, -2.0, 3.0]
        assert payload["right"][0] == [-4.0, -5.0, 6.0]


def test_cli_accepts_positional_or_flag_data_root_and_rejects_both():
    from lerobot_tracelab import server

    pos = server._parse_args(["/tmp/datasets", "--port", "9091", "--profile", "g2"])
    assert pos.data_root == Path("/tmp/datasets")
    assert pos.port == 9091
    assert pos.profile == "g2"

    flag = server._parse_args(["--data-root", "/tmp/datasets"])
    assert flag.data_root == Path("/tmp/datasets")

    with pytest.raises(SystemExit):
        server._parse_args(["/tmp/a", "--data-root", "/tmp/b"])
