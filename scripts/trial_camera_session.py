"""Keep native RGB frames available to successive matched-trial processes."""

import fcntl
import mmap
import os
import struct
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from local_trial_video import policy_scene

STAMP = struct.Struct("d")
SESSION_ENV = "SO101_TRIAL_CAMERA_DIR"


class SessionCamera:
    """Read a private session frame under the publisher's file lock."""

    def __init__(self, directory, name, config):
        self.path = Path(directory) / name
        self.width, self.height = config.width, config.height
        self.is_connected = False

    def connect(self):
        self.file = self.path.open("rb")
        try:
            self.buffer = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
            self.is_connected = True
            self.read_latest()
        except BaseException:
            self.disconnect()
            raise

    def read_latest(self, max_age_ms=500):
        if (self.path.parent / "stop").exists():
            raise RuntimeError("Operator stopped the trial session")
        fcntl.flock(self.file, fcntl.LOCK_SH)
        try:
            (stamp,) = STAMP.unpack_from(self.buffer)
            if (time.perf_counter() - stamp) * 1000 > max_age_ms:
                raise TimeoutError(f"Stale {self.path.name} camera frame")
            return (
                np.frombuffer(self.buffer, np.uint8, offset=STAMP.size)
                .reshape(self.height, self.width, 3)
                .copy()
            )
        finally:
            fcntl.flock(self.file, fcntl.LOCK_UN)

    def disconnect(self):
        if self.is_connected:
            self.buffer.close()
        self.file.close()
        self.is_connected = False


def session_camera_factory(configs):
    return {k: SessionCamera(os.environ[SESSION_ENV], k, cfg) for k, cfg in configs.items()}


def publish(camera, path, stop, ready, errors, healthy):
    from check_cameras import DROP_MAX, LATE_S

    try:
        with path.open("w+b") as file:
            pixels = (
                640 * 480
                if path.name == "scene" and camera.width == 1920
                else camera.height * camera.width
            )
            file.truncate(STAMP.size + pixels * 3)
            with mmap.mmap(file.fileno(), 0) as buffer:
                previous = None
                gaps = []
                while not stop.is_set():
                    camera.async_read(timeout_ms=500)
                    with camera.frame_lock:
                        frame, stamp = camera.latest_frame, camera.latest_timestamp
                    if path.name == "scene" and camera.width == 1920:
                        frame = policy_scene(frame)
                    if stamp == previous:
                        continue
                    fcntl.flock(file, fcntl.LOCK_EX)
                    try:
                        buffer[STAMP.size :] = memoryview(np.ascontiguousarray(frame)).cast("B")
                        STAMP.pack_into(buffer, 0, stamp)
                    finally:
                        fcntl.flock(file, fcntl.LOCK_UN)
                    if previous is not None:
                        gaps.append(stamp - previous)
                    previous = stamp
                    if len(gaps) >= camera.fps * 5:
                        fps = len(gaps) / sum(gaps)
                        drops = sum(g > 1 / camera.fps + LATE_S for g in gaps)
                        if (
                            camera.fps - 2 <= fps <= camera.fps + 1
                            and drops / len(gaps) <= DROP_MAX
                        ):
                            healthy[path.name] = stamp
                        gaps.clear()
                    ready.set()
    except Exception as exc:
        errors.append(exc)
        (path.parent / "stop").touch()
        ready.set()


@contextmanager
def live_cameras(*, hd=False):
    import subprocess
    import sys

    import lerobot_patches  # noqa: F401 - activate native camera scaling before opening either stream
    import yaml
    from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

    args = Path(__file__).with_name("cameras_arg.py")
    configs = yaml.safe_load(subprocess.check_output([sys.executable, str(args)], text=True))
    errors, healthy, cameras = [], {}, {}
    with TemporaryDirectory(prefix="so101-cams-") as tmp, ExitStack() as stack:
        root = Path(tmp)
        for name in ("scene", "wrist"):
            cfg = configs[name].copy()
            cfg.pop("type")
            if hd and name == "scene":
                cfg.update(width=1920, height=1080)
            camera = OpenCVCamera(OpenCVCameraConfig(**cfg))
            camera.connect()
            stack.callback(camera.disconnect)
            stop, ready = threading.Event(), threading.Event()
            thread = threading.Thread(
                target=publish, args=(camera, root / name, stop, ready, errors, healthy)
            )
            thread.start()
            stack.callback(thread.join)
            stack.callback(stop.set)
            if not ready.wait(5) or errors:
                raise RuntimeError(f"Could not publish {name}: {errors}")
            cameras[name] = camera
        yield root, cameras, healthy
