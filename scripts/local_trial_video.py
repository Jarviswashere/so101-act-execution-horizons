"""Per-attempt local exports. One common 24 Hz clock, original timestamps retained."""

import csv
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2


def policy_scene(rgb):
    if rgb.shape[:2] == (480, 640):
        return rgb
    if rgb.shape[:2] != (1080, 1920):
        raise ValueError(rgb.shape)
    return cv2.resize(rgb[:, 240:1680], (640, 480), interpolation=cv2.INTER_AREA)


sizes = {"samsung-1080p": (1920, 1080), "scene-640": (640, 480), "wrist-640": (640, 360)}


def capture(cameras, out, stop, ready):
    writers = []
    try:
        for name, size in sizes.items():
            w = cv2.VideoWriter(
                str(out / (name + ".mp4")), cv2.VideoWriter_fourcc(*"avc1"), 24, size
            )
            if not w.isOpened():
                raise RuntimeError("Video writer failed: " + name)
            writers.append(w)
        with (out / "frames.csv").open("w") as log:
            rows = csv.writer(log)
            rows.writerow(["index", "clock", "scene_time", "wrist_time"])
            start = time.perf_counter()
            i = 0
            while not stop.wait(max(0, start + i / 24 - time.perf_counter())):
                frames = []
                stamps = []
                for key in ("scene", "wrist"):
                    cam = cameras[key]
                    with cam.frame_lock:
                        frames.append(cam.latest_frame)
                        stamps.append(cam.latest_timestamp)
                now = time.perf_counter()
                if now - min(stamps) > 0.5 or now - start - i / 24 > 0.5:
                    raise RuntimeError("Stale export frames")
                hd, wr = frames
                assert hd.shape == (1080, 1920, 3)
                for w, im in zip(
                    writers,
                    (
                        hd,
                        policy_scene(hd),
                        cv2.resize(wr, (640, 360), interpolation=cv2.INTER_AREA),
                    ),
                    strict=True,
                ):
                    w.write(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
                rows.writerow([i, now, *stamps])
                i += 1
                ready.set()
    finally:
        for w in writers:
            w.release()
        ready.set()


def verify(out):
    n = len((out / "frames.csv").read_text().splitlines()) - 1
    for name, size in sizes.items():
        v = cv2.VideoCapture(str(out / (name + ".mp4")))
        try:
            assert n > 1 and int(v.get(7)) == n and (v.get(3), v.get(4)) == size, (
                name,
                n,
                v.get(7),
            )
            v.set(1, n - 1)
            assert v.read()[0], name
        finally:
            v.release()
    return n


def recorded_trial(cameras, run, folder, label, **kwargs):
    out = folder / ("local-" + str(time.time_ns()))
    out.mkdir()
    stop, ready = threading.Event(), threading.Event()
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(capture, cameras, out, stop, ready)
        try:
            if not ready.wait(5):
                raise RuntimeError("Recorder startup timeout")
            if task.done():
                task.result()
            result = run(folder, label, **kwargs)
        finally:
            stop.set()
            task.result()
    verify(out)
    out.rename(folder / label / "local")
    return result
