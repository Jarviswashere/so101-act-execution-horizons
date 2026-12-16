#!/usr/bin/env python3
"""Check every camera in config/cameras.yaml: find it by name, measure real fps, pass or fail.

Usage:
  scripts/check_cameras.py                # 20 s test, windows shown
  scripts/check_cameras.py --seconds 60   # longer test (the full check uses 60)
  scripts/check_cameras.py --no-window    # headless, for preflight
  scripts/check_cameras.py --list         # only print the cameras macOS sees

On macOS the OpenCV index can change after a replug. This tool matches cameras by the
device name macOS reports, rewrites the index in the YAML when it moved, and writes
.state/cameras_ok on a full pass so teleop.sh knows the check is fresh.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import yaml

ARM_DIR = Path(__file__).resolve().parent.parent
CONFIG = ARM_DIR / "config" / "cameras.yaml"
STAMP = ARM_DIR / ".state" / "cameras_ok"
FFMPEG = Path("/opt/homebrew/opt/ffmpeg@8/bin/ffmpeg")
FPS_MIN, FPS_MAX, DROP_MAX = 28.0, 31.0, 0.01
LATE_S = 0.050  # a frame later than (1/fps + 50 ms) counts as a drop
HANG_GRACE_S = 15.0  # a camera still busy this long after the measurement window is wedged
WEDGED = (
    "hung inside a read, camera is wedged (the IMX179 does this after a failed open). "
    "Unplug its USB cable, wait 3 s, plug it back in, rerun."
)
LATEST: dict = {}  # key -> latest frame, drawn by the main thread (macOS needs that)


@dataclass
class Result:
    key: str
    status: str  # PASS, FAIL, SKIPPED
    reason: str = ""
    fps: float = 0.0
    frames: int = 0
    drops: int = 0
    samples: list[float] = field(default_factory=list)


def list_os_cameras() -> list[str]:
    """Names of video devices in AVFoundation order. That order is the OpenCV index on macOS."""
    if not FFMPEG.exists():
        sys.exit(f"FAIL: {FFMPEG} not found. Run: brew install ffmpeg@8")
    proc = subprocess.run(
        [str(FFMPEG), "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        capture_output=True,
        text=True,
    )
    names: list[str] = []
    in_video = False
    for line in proc.stderr.splitlines():
        if "AVFoundation video devices" in line:
            in_video = True
            continue
        if "AVFoundation audio devices" in line:
            break
        if in_video and "] [" in line:
            names.append(line.split("] ", 2)[-1].strip())
    return [n for n in names if not n.startswith("Capture screen")]


_FINGERPRINTS: dict[int, tuple[int, int, int]] | None = None


def opencv_fingerprints() -> dict[int, tuple[int, int, int]]:
    """Open each OpenCV index once with no settings and record (default width, height, driver fps).

    Neither the macOS name list order nor its relation to OpenCV's numbering is stable on this Mac,
    so cameras are told apart by what the driver reports by default. Measured 2026-10-10:
    Samsung SlimFit 1920x1080 @ 24, Waveshare IMX179 1920x1080 @ 15.
    """
    global _FINGERPRINTS
    if _FINGERPRINTS is not None:
        return _FINGERPRINTS
    out: dict[int, tuple[int, int, int]] = {}
    for idx in range(
        len(list_os_cameras())
    ):  # one per camera macOS lists, so no out-of-range warning
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            break
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        f = int(round(cap.get(cv2.CAP_PROP_FPS)))
        cap.release()
        out[idx] = (w, h, f)
    _FINGERPRINTS = out
    return out


_CLAIMED: set[int] = set()


def resolve_index(
    key: str, cam: dict, os_names: list[str], strict: bool = False
) -> tuple[int | None, str]:
    """strict=True: only an exact fingerprint match counts (first pass). strict=False: also accept the
    last unclaimed index (second pass). Driver-default frame rates wander (the IMX179 says 15 or 25, the
    Samsung 24 or 5), so exact matches are claimed first and the leftover camera gets the leftover index."""
    name = (cam.get("name") or "").strip()
    if not name:
        return None, (
            f"{key}: no name in {CONFIG.name}. Plug the camera in, run --list, and copy its "
            "name into the YAML."
        )
    if name not in os_names:
        return None, f"{key}: '{name}' not connected. Replug it and rerun."
    fp = cam.get("fingerprint")
    last = int(cam.get("index", -1))
    if not fp:
        return (
            last,
            f"{key}: no fingerprint in YAML, trusting index {last}. Run scripts/identify_cameras.py to set one.",
        )
    fps_ok = fp["fps"] if isinstance(fp["fps"], list) else [fp["fps"]]
    want = (int(fp["width"]), int(fp["height"]), [int(f) for f in fps_ok])
    prints = opencv_fingerprints()
    free = [i for i in prints if i not in _CLAIMED]
    # The default frame rate a driver reports wanders between runs (it keeps the last rate set, or
    # drops on a slow link), so the fingerprint lists every rate seen for that camera.
    matches = [i for i in free if prints[i][:2] == want[:2] and prints[i][2] in want[2]]
    if len(matches) == 1:
        idx = matches[0]
        how = f"matched by fingerprint {want}"
    elif strict:
        return None, f"{key}: no exact fingerprint match yet (seen {prints}), second pass"
    elif not matches and len(free) == 1 and len(os_names) == len(prints):
        # Some cameras report a different default frame rate from run to run (the IMX179 says 15
        # or 25). With every other camera already claimed, the last free index must be this one.
        idx = free[0]
        how = f"fingerprint {want} not seen (got {prints[idx]}), took the only unclaimed index"
    elif not matches:
        return (
            None,
            f"{key}: no free OpenCV camera reports default {want}. Seen: {prints}. Run scripts/identify_cameras.py and fix the fingerprint.",
        )
    else:
        return (
            None,
            f"{key}: fingerprint {want} is ambiguous between indexes {matches}. Pick another fingerprint.",
        )
    _CLAIMED.add(idx)
    note = "" if idx == last else f" (was {last}, YAML updated)"
    return idx, f"{key}: '{name}' {how} at OpenCV index {idx}{note}"


def resolve_indices(cams, os_names):
    _CLAIMED.clear()
    resolved: dict[str, tuple[int | None, str]] = {}
    for key, cam in cams.items():
        idx, msg = resolve_index(key, cam, os_names, strict=True)
        if idx is not None:
            resolved[key] = (idx, msg)
    for key, cam in cams.items():
        if key not in resolved:
            resolved[key] = resolve_index(key, cam, os_names)
    return resolved


def _first_frame(cap, budget_s: float = 4.0, pause: float = 0.1):
    """Some cameras need a moment after a format change before the first frame arrives.
    Time-bounded, not try-bounded: a failed read on the IMX179 takes about 1 s."""
    t_end = time.monotonic() + budget_s
    while time.monotonic() < t_end:
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame
        time.sleep(pause)
    return None


def open_camera(key: str, cam: dict, index: int):
    # Try the preferred format first, then fall back. Each attempt reopens the device.
    want = (int(cam["width"]), int(cam["height"]))
    native = bool(cam.get("capture_width") and cam.get("capture_height"))
    if native:
        # Camera only streams at its native size; the pipeline downscales each frame in software.
        want = (int(cam["capture_width"]), int(cam["capture_height"]))
    attempts = [
        (
            "MJPG",
            "codec_first",
        ),  # MJPEG at the requested size: what we want for two cameras on USB 2
        (
            "MJPG",
            "size_first",
        ),  # same, but size set before codec (some cameras only honour this order)
        (None, "size_first"),  # camera's default codec at the requested size
        (None, "default"),  # whatever the camera offers by default (last resort, will be flagged)
    ]
    if native:
        # This camera streams only when nothing but the fps is set before the first frame: a FOURCC
        # or size set right after open (even to its own default) leaves it giving no frames.
        attempts = [(None, "default")]
    frame = None
    cap = None
    mode = ""
    t_start = time.monotonic()

    def log(msg: str) -> None:
        print(f"  [{key} {time.monotonic() - t_start:5.1f}s] {msg}", flush=True)

    for fourcc, order in attempts:
        log(f"open index {index}, attempt {fourcc or 'no codec'}, {order}")
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                "could not open. Allow camera access for this terminal app in System Settings > "
                "Privacy & Security > Camera, restart it, and close any app using the camera."
            )
        if order == "codec_first" and fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        if order != "default":
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, want[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, want[1])
        if order == "size_first" and fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        if not native:
            cap.set(cv2.CAP_PROP_FPS, int(cam["fps"]))
        log(
            f"driver says {cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} @ {cap.get(cv2.CAP_PROP_FPS):.0f}, waiting for first frame"
        )
        frame = _first_frame(cap)
        got = (frame.shape[1], frame.shape[0]) if frame is not None else None
        log(f"first frame: {got[0]}x{got[1]}" if got else "no frame in 4 s")
        if native and frame is not None:
            # Only now, with frames flowing, ask for the rate. On a fresh plug an fps set before
            # the first frame also left the IMX179 silent (2026-10-12).
            cap.set(cv2.CAP_PROP_FPS, int(cam["fps"]))
            log(f"fps set after first frame, driver says @ {cap.get(cv2.CAP_PROP_FPS):.0f}")
            frame = _first_frame(cap)
            log("still streaming" if frame is not None else "stream died after the fps set")
        if frame is not None and (got == want or order == "default"):
            mode = f"{fourcc or 'default codec'}, {order}"
            break
        cap.release()
        cap = None
        frame = None
    if frame is None or cap is None:
        raise RuntimeError(
            "opened but gave no frame in any format (in use by another app, or a bad cable/hub port?)"
        )
    return cap, frame, want, mode, native, log


def measure(key: str, cam: dict, index: int, seconds: float, window: bool, out: Result) -> None:
    try:
        cap, frame, want, mode, native, log = open_camera(key, cam, index)
    except RuntimeError as exc:
        out.status, out.reason = "FAIL", str(exc)
        return
    if mode != "MJPG, codec_first" and not native:
        out.reason = f"used {mode}; "
    target = 1.0 / float(cam["fps"])
    h, w = frame.shape[:2]
    if (w, h) != want:
        out.reason = f"size is {w}x{h}, wanted {want[0]}x{want[1]}; "
    t_end = time.monotonic() + seconds
    last = time.monotonic()
    next_report = last + 5.0
    log(f"streaming, measuring {seconds:.0f} s")
    while time.monotonic() < t_end:
        ok, frame = cap.read()
        now = time.monotonic()
        if now >= next_report:
            log(f"{len(out.samples)} frames, {out.drops} drops so far")
            next_report = now + 5.0
        if not ok:
            out.drops += 1
            continue
        gap = now - last
        last = now
        out.samples.append(gap)
        if gap > target + LATE_S:
            out.drops += 1
        if window:
            if want != (int(cam["width"]), int(cam["height"])):
                frame = cv2.resize(
                    frame, (int(cam["width"]), int(cam["height"])), interpolation=cv2.INTER_AREA
                )
            rot = int(cam.get("rotation", 0))
            if rot == 90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif rot == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif rot == -90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            cv2.putText(frame, key, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            LATEST[key] = frame
    log("window closed, releasing")
    cap.release()
    log("released")
    out.frames = len(out.samples)
    elapsed = sum(out.samples) or 1e-9
    out.fps = out.frames / elapsed
    drop_rate = out.drops / max(out.frames, 1)
    want_fps = float(cam["fps"])
    fps_min, fps_max = want_fps - 2.0, want_fps + 1.0
    if fps_min <= out.fps <= fps_max and drop_rate <= DROP_MAX:
        out.status = "PASS"
    else:
        out.status = "FAIL"
        out.reason += f"fps {out.fps:.1f} (want {fps_min:.0f}-{fps_max:.0f}), drops {drop_rate:.1%}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--seconds", type=float, default=20.0, help="measure for this long (default 20)"
    )
    ap.add_argument("--no-window", action="store_true", help="do not show camera windows")
    ap.add_argument("--list", action="store_true", help="only list the cameras macOS sees")
    args = ap.parse_args()

    os_names = list_os_cameras()
    print("Cameras macOS sees (index: name):")
    for i, n in enumerate(os_names):
        print(f"  {i}: {n}")
    if not os_names:
        print("  none. Plug a camera in. If one is plugged in, allow camera access for this")
        print("  terminal app: System Settings > Privacy & Security > Camera, then restart it.")
    if args.list:
        return 0

    if not CONFIG.exists():
        sys.exit(f"FAIL: {CONFIG} missing")
    cfg = yaml.safe_load(CONFIG.read_text())
    cams: dict = cfg["cameras"]

    results: dict[str, Result] = {}
    threads: list[threading.Thread] = []
    hung: list[str] = []
    changed = False
    resolved = resolve_indices(cams, os_names)
    for key, cam in cams.items():
        idx, msg = resolved[key]
        print(msg)
        res = Result(key=key, status="FAIL", reason=msg)
        results[key] = res
        if idx is None:
            if not cam.get("required", True):
                res.status = "SKIPPED"
            continue
        if idx != int(cam.get("index", -1)):
            cam["index"] = idx
            changed = True
        t = threading.Thread(
            target=measure,
            args=(key, cam, idx, args.seconds, not args.no_window),
            kwargs={"out": res},
            name=key,
            daemon=True,  # a read stuck in the driver cannot be interrupted; we exit without it
        )
        threads.append(t)

    if threads:
        print(f"Measuring {len(threads)} camera(s) for {args.seconds:.0f} s ...")
        for t in threads:
            t.start()
        # _first_frame may take 3 s per attempt x 4 attempts before the window even starts.
        deadline = time.monotonic() + args.seconds + 15.0 + HANG_GRACE_S
        hung = []
        while any(t.is_alive() for t in threads):
            if time.monotonic() > deadline:
                hung = [t.name for t in threads if t.is_alive()]
                for name in hung:
                    results[name].status, results[name].reason = "FAIL", WEDGED
                print(
                    f"TIMEOUT: {', '.join(hung)} still busy {HANG_GRACE_S:.0f} s after the window closed"
                )
                break
            if args.no_window:
                time.sleep(0.1)
                continue
            for key, frame in list(LATEST.items()):
                cv2.imshow(key, frame)
            cv2.waitKey(30)
        if not args.no_window:
            cv2.destroyAllWindows()
            cv2.waitKey(1)

    if changed:
        CONFIG.write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"Rewrote {CONFIG.relative_to(ARM_DIR)} with new index values")

    print()
    all_ok = True
    for key, r in results.items():
        line = f"{r.status:8} {key}"
        if r.status == "PASS":
            line += f"  {r.fps:.1f} fps, {r.frames} frames, {r.drops} drops"
        else:
            line += f"  {r.reason}"
        print(line)
        if r.status == "FAIL":
            all_ok = False

    if all_ok:
        STAMP.parent.mkdir(exist_ok=True)
        STAMP.write_text(f"{time.time():.0f}\n")
        print("\nPASS")
        return 0
    print("\nFAIL: fix the cameras above and rerun")
    if hung:
        sys.stdout.flush()
        os._exit(1)  # the stuck thread would keep the interpreter alive forever
    return 1


if __name__ == "__main__":
    sys.exit(main())
