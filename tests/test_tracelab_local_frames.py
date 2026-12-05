"""Orientation decoding and playback of current-frame local coordinate axes."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lerobot_tracelab import datasets, server
from lerobot_tracelab.profiles import load_profiles

IDENTITY = np.eye(3)
RZ90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


@pytest.fixture
def pose_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "_DATA_ROOT", tmp_path)
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)

    g2 = load_profiles().profiles["g2"]
    assert g2.pose_names is not None
    pose_names = g2.pose_names
    pose_dim = len(pose_names)

    def write(*, renamed=False):
        state_key, action_key = ("measured", "commanded") if renamed else (g2.arms_key, g2.action_arms_key)
        assert action_key is not None
        state = np.zeros((3, pose_dim))
        action = np.zeros_like(state)
        for index in (0, 10):
            state[:, index : index + 3] = [0.1, 0.2, 0.3]
            action[:, index : index + 3] = [0.4, 0.5, 0.6]
            state[:, index + 3 : index + 9] = [1, 0, 0, 0, 1, 0]
            action[:, index + 3 : index + 9] = [0, 1, 0, -1, 0, 0]
        state[1, 3:9] = [0, 1, 0, -1, 0, 0]
        state[2, 3:9] = 0  # Invalid orientation must not stop position playback.
        order = list(range(pose_dim))
        order[3:9] = [8, 7, 6, 5, 4, 3]
        names = [pose_names[i] for i in order]
        info = {
            "codebase_version": "v2.1",
            "fps": 30,
            "features": {
                key: {"dtype": "float32", **({} if renamed else {"names": names})}
                for key in (state_key, action_key)
            },
            "wholebody_export": {
                "keys": {"state_pose": state_key, "action_pose": action_key},
                "layouts": {role: {"names": names} for role in ("state_pose", "action_pose")},
            },
        }
        (root / "meta/info.json").write_text(json.dumps(info))
        pq.write_table(
            pa.table(
                {
                    "timestamp": [0.0, 1 / 30, 2 / 30],
                    "frame_index": [0, 1, 2],
                    state_key: state[:, order].tolist(),
                    action_key: action[:, order].tolist(),
                }
            ),
            root / "data/chunk-000/episode_000000.parquet",
        )
        return root

    return write


@pytest.mark.parametrize("source", ["state", "action", "both"])
@pytest.mark.parametrize("renamed", [False, True])
def test_episode_axes_follow_recorded_orientation(pose_dataset, source, renamed):
    from fastapi.testclient import TestClient

    root = pose_dataset(renamed=renamed)
    with TestClient(server.app) as client:
        response = client.get(
            "/api/episode",
            params={"dataset_path": str(root), "episode_index": 0, "profile": "g2", "pose_source": source},
        )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["point_label"] == f"法兰 · {'state+action' if source == 'both' else source}"
    assert data["frame_label"] == "法兰"
    assert data["duration"] == pytest.approx(0.1)
    np.testing.assert_allclose(data["left_axes"][0], RZ90.T if source == "action" else IDENTITY)
    np.testing.assert_allclose(data["left_axes"][1], RZ90.T)
    if source != "action":
        assert data["left_axes"][2] is None
        assert any("1 帧姿态无效" in warning for warning in data["warnings"])
    if source == "both":
        np.testing.assert_allclose(data["left_action_axes"][0], RZ90.T)
        np.testing.assert_allclose(data["right_action_axes"][2], RZ90.T)
    assert data["left"][2] == ([0.4, 0.5, 0.6] if source == "action" else [0.1, 0.2, 0.3])
    assert data["videos"] == []


def test_degenerate_rotations_are_absent_and_mirrors_follow_display_coordinates():
    g2 = load_profiles().profiles["g2"]
    assert g2.pose_names is not None
    values = np.zeros((4, len(g2.pose_names)))
    values[:, 3:9] = [[1, 0, 0, 0, 1, 0], [0] * 6, [1, 0, 0, 2, 0, 0], [np.nan, 0, 0, 0, 1, 0]]
    axes = server.local_axes(
        values, {}, g2.arms_key, (0, 1, 2), (-1, 1, 1), fallback_names=g2.pose_names
    )
    assert axes is not None
    np.testing.assert_allclose(axes[0], np.diag([-1, 1, 1]))
    assert axes[1:] == [None, None, None]
    assert server.local_axes(values, {}, "unknown.pose", (0, 1, 2), (1, 1, 1)) is None


def test_named_quaternion_axes_and_missing_orientation():
    names = [f"left_{name}" for name in ("x", "y", "z", "qw", "qx", "qy", "qz")]
    values = np.array([[0, 0, 0, np.sqrt(0.5), 0, 0, np.sqrt(0.5)], [0] * 7])
    axes = server.local_axes(values, {"names": [names]}, "custom.pose", (0, 1, 2), (1, 1, 1))
    assert axes is not None
    np.testing.assert_allclose(axes[0], RZ90.T, atol=1e-14)
    assert axes[1] is None
    assert server.local_axes(values[:, :3], {"names": names[:3]}, "custom.xyz", (0, 1, 2), (1, 1, 1)) is None


def test_local_frame_playback_and_visibility():
    node = os.environ.get("NODE_BINARY") or shutil.which("node")
    if node is None:
        pytest.skip("Node.js 18+ is needed for the viewer script test")
    version = subprocess.check_output([node, "--version"], text=True).strip()
    if int(version.lstrip("v").split(".")[0]) < 18:
        pytest.skip("viewer uses browser ES2022 syntax; set NODE_BINARY to Node.js 18+")
    subprocess.run([node, str(Path(__file__).with_suffix(".cjs"))], check=True, timeout=15)
