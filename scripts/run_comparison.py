"""Trial subprocess, log and camera checks used by the SO-101 comparison."""

import datetime
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2

ARM = Path(__file__).resolve().parents[1]


def cue(message):
    print(message, flush=True)
    subprocess.run(["/usr/bin/say", "-r", "215", message], check=False)


def run_trial(pose_dir, setting, *, policy_args, extra_env=None):
    trial = pose_dir / setting
    if trial.exists():
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        trial.rename(pose_dir / f"{setting}-aborted-{timestamp}")
    trial.mkdir()
    video = trial / "cameras.mp4"
    env = dict(os.environ, BLOCK_TO_BOWL_TRIAL_VIDEO=str(video))
    env.update(extra_env or {})
    log_path = trial / "rollout.log"
    with (
        log_path.open("x") as log,
        subprocess.Popen(
            [str(ARM / "scripts/run_policy.sh"), *policy_args],
            cwd=ARM,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as process,
    ):
        for line in process.stdout:
            log.write(line)
            log.flush()
            if any(
                phrase in line
                for phrase in (
                    "Loading policy",
                    "control loop started",
                    "Duration limit reached",
                    "disconnected",
                    "wrote outputs",
                    "Error",
                    "REFUSED",
                    "network ",
                )
            ):
                print(line.rstrip(), flush=True)
        status = process.wait()
    log = log_path.read_text()
    end_marker = (
        "Operator ended episode"
        if (extra_env or {}).get("SO101_TRIAL_CAMERA_DIR")
        else "Duration limit reached"
    )
    required = (end_marker, "SOFollower disconnected", "Rollout finished")
    if status or any(marker not in log for marker in required):
        raise RuntimeError(f"Trial stopped. See {log_path}")
    match = re.search(r"wrote (outputs/probe/[^\s]+\.csv)", log)
    if not match:
        raise RuntimeError(f"Missing telemetry for {trial}")
    (trial / "telemetry.csv").symlink_to(ARM / match[1])
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Unreadable video: {video}")
    start_image = frame[:, :480]
    cv2.imwrite(str(trial / "overhead-start.jpg"), start_image)
    return start_image


def camera_stamp_fresh():
    stamp = ARM / ".state/cameras_ok"
    return stamp.exists() and time.time() - int(stamp.read_text()) <= 28 * 60


def check_camera_stamp():
    if not camera_stamp_fresh():
        cue("Refreshing the camera check. The arm is disconnected.")
        subprocess.run(
            [sys.executable, "scripts/check_cameras.py", "--no-window", "--seconds", "10"],
            cwd=ARM,
            check=True,
        )
