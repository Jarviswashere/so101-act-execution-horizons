"""Require an explicitly measured wrist envelope before running the hardware path."""

import os


def envelope(robot_id):
    if not robot_id or os.getenv("WRIST_FOLLOWER_ID") != robot_id:
        raise ValueError("No measured camera clearance profile for this follower ID")
    try:
        motor, offset, low, high = (
            int(os.environ[key])
            for key in [
                "WRIST_MOTOR_ID",
                "WRIST_HOMING_OFFSET",
                "WRIST_MIN_TICKS",
                "WRIST_MAX_TICKS",
            ]
        )
    except (KeyError, ValueError) as exc:
        raise ValueError("Incomplete wrist profile. See .env.example") from exc
    if motor != 5 or not 0 <= low < high <= 4095:
        raise ValueError("Expected SO-101 motor 5 and ordered encoder limits")
    if robot_id == "follower_a" and (offset != -1721 or low < 260 or high > 2220):
        raise ValueError("Profile conflicts with the original follower_a camera guard")
    return motor, offset, low, high
