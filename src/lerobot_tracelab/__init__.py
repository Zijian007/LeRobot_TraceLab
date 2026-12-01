"""Offline LeRobot v2.1 EE trajectory, local frame, and camera viewer.

Start with::

    python -m lerobot_tracelab.server --data-root /path/to/recorded

or ``python ee_video_viewer.py``. Does not import GDK or ``wholebody``.
"""

from lerobot_tracelab.profiles import (
    DEFAULT_DATA_ROOT,
    POSE_SOURCES,
    WHOLEBODY_PROFILE_NAME,
    wholebody_profile,
)

__all__ = [
    "DEFAULT_DATA_ROOT",
    "POSE_SOURCES",
    "WHOLEBODY_PROFILE_NAME",
    "wholebody_profile",
]
