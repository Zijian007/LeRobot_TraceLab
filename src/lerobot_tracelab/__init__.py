"""Standalone LeRobot v2.1 trajectory, local-axes, and multi-camera viewer.

Start the web UI with::

    python -m lerobot_tracelab --data-root /path/to/datasets
"""

from __future__ import annotations

from lerobot_tracelab.datasets import (
    DEFAULT_DATA_ROOT,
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
    load_profiles,
    normalize_pose_source,
)

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_DATA_ROOT",
    "POSE_SOURCES",
    "ProfileConfig",
    "ProfilesFileConfig",
    "get_data_root",
    "list_dataset_episodes",
    "list_lerobot_v21_datasets",
    "load_profiles",
    "normalize_pose_source",
    "resolve_dataset",
    "set_data_root",
    "summarize_dataset",
]
