"""Hard-delete + renumber for LeRobot v2.1."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

pytest.importorskip("episode_recorder")

from episode_recorder.contracts.plugin import CameraSpec, ColumnSpec  # noqa: E402
from episode_recorder.server.dataset import (  # noqa: E402
    V21,
    DatasetWriter,
    EpisodePayload,
    dataset_write_lock,
    read_jsonl,
)
from episode_recorder.server.dataset import V21_DATA_PATH as DEFAULT_DATA_PATH  # noqa: E402
from episode_recorder.server.dataset import V21_VIDEO_PATH as DEFAULT_VIDEO_PATH  # noqa: E402

from lerobot_tracelab.delete_v21 import (  # noqa: E402
    DeleteEpisodeError,
    delete_episode_v21,
)
from lerobot_tracelab.profiles import g2_pose_constants, wholebody_profile  # noqa: E402


def _build_mini_dataset(root: Path, lengths: tuple[int, ...] = (3, 5, 4)) -> DatasetWriter:
    state_pose, action_pose, _pose_dim, pose_names = g2_pose_constants()
    profile = wholebody_profile()
    columns = (
        ColumnSpec(key=state_pose, names=pose_names),
        ColumnSpec(key=action_pose, names=pose_names),
    )
    camera_names = ("head", "left_wrist", "right_wrist")
    cameras = tuple(
        CameraSpec(name=name, feature_key=feature_key)
        for name, feature_key in zip(camera_names, profile["video_keys"], strict=True)
    )
    writer = DatasetWriter(
        root,
        format=V21,
        fps=30,
        robot_type="g2",
        columns=columns,
        cameras=cameras,
        contract={"plugin": "g2_test"},
        info_extra={"wholebody_export": {"writer": "episode_recorder"}},
    )
    for index, length in enumerate(lengths):
        videos = {camera.feature_key: root.parent / f"{index}-{camera.name}.mp4" for camera in cameras}
        for path in videos.values():
            path.write_bytes(b"encoded camera video")
        writer.commit(
            EpisodePayload(
                task="pick",
                length=length,
                columns={column.key: np.zeros((length, column.size), dtype=column.dtype) for column in columns},
                videos=videos,
                video_shapes=dict.fromkeys(videos, (48, 64)),
                row={"episode_recorder_id": f"take-{index}", "outcome": "success", "task_id": "1", "pack_id": "test"},
            )
        )
    return writer


class DeleteV21Tests(unittest.TestCase):
    def test_delete_middle_renumbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            writer = _build_mini_dataset(root, (3, 5, 4))
            result = delete_episode_v21(root, 1)
            self.assertEqual(result["deleted"], 1)
            self.assertEqual(result["remaining"], 2)
            self.assertEqual(result["frames_removed"], 5)

            info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
            self.assertEqual(info["total_episodes"], 2)
            self.assertEqual(info["total_frames"], 7)
            self.assertEqual(info["splits"], {"train": "0:2"})
            self.assertEqual(info["episode_recorder"]["format"], V21)
            self.assertEqual(info["wholebody_export"]["writer"], "episode_recorder")
            writer.check_compatible()

            episodes = read_jsonl(root / "meta" / "episodes.jsonl")
            self.assertEqual([row["episode_index"] for row in episodes], [0, 1])
            self.assertEqual([row["length"] for row in episodes], [3, 4])
            self.assertEqual(episodes[1]["episode_recorder_id"], "take-2")
            stats = read_jsonl(root / "meta" / "episodes_stats.jsonl")
            self.assertEqual([row["episode_index"] for row in stats], [0, 1])

            # Old middle files gone; former ep2 now at index 1.
            mid = root / DEFAULT_DATA_PATH.format(episode_chunk=0, episode_index=2)
            self.assertFalse(mid.exists())
            kept = root / DEFAULT_DATA_PATH.format(episode_chunk=0, episode_index=1)
            self.assertTrue(kept.is_file())
            table = pq.read_table(kept)
            original = root / DEFAULT_DATA_PATH.format(episode_chunk=0, episode_index=0)
            self.assertEqual(table.schema, pq.read_schema(original))
            expected_columns = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
            expected_columns.update(column.key for column in writer.columns)
            self.assertEqual(set(table.column_names), expected_columns)
            self.assertEqual(set(table["episode_index"].to_pylist()), {1})
            self.assertEqual(table["index"].to_pylist(), [3, 4, 5, 6])

            for camera in writer.cameras:
                self.assertTrue(
                    (
                        root
                        / DEFAULT_VIDEO_PATH.format(
                            episode_chunk=0, video_key=camera.feature_key, episode_index=1
                        )
                    ).is_file()
                )
                self.assertFalse(
                    (
                        root
                        / DEFAULT_VIDEO_PATH.format(
                            episode_chunk=0, video_key=camera.feature_key, episode_index=2
                        )
                    ).exists()
                )

    def test_recorder_commit_in_progress_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            _build_mini_dataset(root)
            with dataset_write_lock(root), self.assertRaisesRegex(DeleteEpisodeError, "正在写入"):
                self.assertTrue((root.parent / f".{root.name}.write.lock").is_file())
                delete_episode_v21(root, 0)
            self.assertEqual(delete_episode_v21(root, 0)["deleted"], 0)  # lock released: delete proceeds

    def test_missing_episode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            _build_mini_dataset(root)
            with self.assertRaisesRegex(DeleteEpisodeError, "找不到"):
                delete_episode_v21(root, 9)


if __name__ == "__main__":
    unittest.main()
