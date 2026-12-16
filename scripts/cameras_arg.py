#!/usr/bin/env python3
"""Print the --robot.cameras value built from config/cameras.yaml.

Used by teleop.sh and record.sh so the indexes are always the latest ones check_cameras.py wrote.
Cameras with required: false and no name are left out. Exit 1 if no camera is usable.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parent.parent / "config" / "cameras.yaml"


def main() -> int:
    cams = yaml.safe_load(CONFIG.read_text())["cameras"]
    if os.environ.get("WRIST_CAMERA_FIRST") == "1" and "wrist" in cams:
        cams = {"wrist": cams["wrist"], **cams}
    parts = []
    for key, cam in cams.items():
        if not (cam.get("name") or "").strip():
            if cam.get("required", True):
                print(f"FAIL: camera '{key}' has no name in {CONFIG.name}", file=sys.stderr)
                return 1
            continue
        w, h = int(cam["width"]), int(cam["height"])
        rot = int(cam.get("rotation", 0))
        if rot in (90, -90):
            # LeRobot's width/height are the size AFTER rotation; it asks the sensor for the swapped
            # size. The YAML keeps the sensor's native size, so swap here.
            w, h = h, w
        extra = ""
        if cam.get("fourcc"):
            extra += f", fourcc: {cam['fourcc']}"
        if cam.get("warmup_s"):
            extra += f", warmup_s: {int(cam['warmup_s'])}"
        if cam.get("backend"):
            extra += f", backend: {int(cam['backend'])}"
        parts.append(
            f"{key}: {{type: opencv, index_or_path: {int(cam['index'])}, "
            f"width: {w}, height: {h}, fps: {int(cam['fps'])}, rotation: {rot}{extra}}}"
        )
    if not parts:
        print("FAIL: no usable camera in cameras.yaml", file=sys.stderr)
        return 1
    print("{" + ", ".join(parts) + "}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
