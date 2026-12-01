#!/usr/bin/env python3
"""CLI shim for the unified LeRobot TraceLab viewer.

Launches ``lerobot_tracelab.server`` directly from source without requiring an
editable install. Supports both the built-in ``Wholebody`` profile (G2 /
wholebody datasets) and the YAML profiles in ``ee_video_viewer.yaml``
(``H01``, ``RoboDojo``, ``Ebench``, ``Robocasa365``, ``RoboTwin2``, etc.).

Examples::

    python ee_video_viewer.py
    python ee_video_viewer.py --data-root /path/to/recorded --port 9090
    python ee_video_viewer.py --profile H01
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from lerobot_tracelab.server import app, main  # noqa: E402,F401

if __name__ == "__main__":
    main()
