"""One camera window for placement, autonomous rollout and scoring."""

import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from local_trial_video import policy_scene, recorded_trial
from trial_camera_session import SESSION_ENV, live_cameras

ARM = Path(__file__).resolve().parents[1]
WINDOW = "SO-101 trials | overhead and wrist"
CHECKLIST = ARM / "TRIAL_CHECKLIST.md"


def checklist_lines():
    return [
        line.removeprefix("## ").removeprefix("- [ ] ")
        for line in CHECKLIST.read_text().splitlines()
        if line.startswith(("## ", "- [ ] "))
    ]


def display(cameras, title, prompt, lines, reference=None):
    scene = cv2.resize(policy_scene(cameras["scene"].read_latest()), (480, 360))
    wrist = cv2.resize(cameras["wrist"].read_latest(), (480, 270))
    wrist = cv2.copyMakeBorder(wrist, 45, 45, 0, 0, cv2.BORDER_CONSTANT)
    live = cv2.cvtColor(np.hstack([scene, wrist]), cv2.COLOR_RGB2BGR)
    canvas = np.zeros((445 + 21 * len(lines), 960, 3), np.uint8)
    canvas[40:400] = live
    if reference is not None:
        # A labelled inset leaves the reference out of the live camera images.
        extra = np.zeros((canvas.shape[0], 240, 3), np.uint8)
        extra[40:220] = cv2.resize(reference, (240, 180))
        cv2.putText(extra, "Match this start", (10, 26), 0, 0.55, (230, 230, 230), 1)
        canvas = np.hstack([canvas, extra])
    cv2.putText(canvas, title, (10, 27), 0, 0.65, (250, 250, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, prompt, (10, 429), 0, 0.52, (80, 230, 255), 1, cv2.LINE_AA)
    for i, line in enumerate(lines):
        color = (100, 230, 255) if line.startswith("Before ") else (230, 230, 230)
        cv2.putText(canvas, line, (10, 452 + 21 * i), 0, 0.53, color, 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, canvas)
    key = cv2.waitKey(30) & 255
    return 27 if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1 else key


def verify_evidence(attempt):
    video = cv2.VideoCapture(str(attempt / "cameras.mp4"))
    try:
        last = int(video.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
        if last < 1:
            raise RuntimeError(f"Empty trial video in {attempt}")
        video.set(cv2.CAP_PROP_POS_FRAMES, last)
        ok, frame = video.read()
        if not ok or frame.shape[:2] != (360, 960):
            raise RuntimeError(f"Cannot read final two-view frame in {attempt}")
    finally:
        video.release()
    with (attempt / "telemetry.csv").open() as file:
        rows = csv.DictReader(file)
        if not all(
            k in (rows.fieldnames or ()) for k in ("t_s", "goal gripper.pos", "present gripper.pos")
        ) or not next(rows, None):
            raise RuntimeError(f"Missing joint trace in {attempt}")


def run_session(
    session,
    cells,
    labels,
    checkpoints,
    completed,
    fixed_angle,
    run_trial,
    reference_positions=None,
    reference_images=None,
    *,
    score_later=False,
    local_hd=False,
):
    lines = checklist_lines()
    if score_later:
        lines = lines[: lines.index("Before resetting")] + [
            "N advances without scoring. Wait for return before resetting.",
            (
                "Restore the same block pose for the second checkpoint. Space starts each attempt."
                if len(labels) > 1
                else "Place the block for the next episode. Space starts each attempt."
            ),
        ]
    next_label = "N next" if score_later else "N finish & score"
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1000, 710)
    try:
        with live_cameras(hd=local_hd) as (root, cameras, healthy), ThreadPoolExecutor(1) as pool:
            if local_hd:
                run_trial = partial(recorded_trial, cameras, run_trial)
            for cell in range(1, cells + 1):
                if all({"cell": cell, "checkpoint": label} in completed for label in labels):
                    continue
                folder = session / f"cell-{cell:02d}"
                folder.mkdir(exist_ok=True)
                prior = next((e for e in completed if e["cell"] == cell), None)
                position = reference_positions[cell - 1] if reference_positions else cell
                ref = None
                if reference_images is not None:
                    photo = reference_images[position]
                    ref = cv2.imread(str(photo))
                    if ref is None:
                        raise RuntimeError(f"Missing placement reference {photo}")
                elif os.environ.get("SO101_PLACEMENT_REFERENCES"):
                    photo = (
                        Path(os.environ["SO101_PLACEMENT_REFERENCES"])
                        / f"cell-{position:02d}"
                        / "ACT-280 70k"
                        / "overhead-start.jpg"
                    )
                    ref = cv2.imread(str(photo))
                    if ref is None:
                        raise RuntimeError(f"Missing placement reference {photo}")
                if prior and reference_images is None:
                    ref = cv2.imread(str(folder / prior["checkpoint"] / "overhead-start.jpg"))
                    if ref is None:
                        raise RuntimeError("Missing matched start photo")
                offset = (cell - 1) % len(labels)
                for label in labels[offset:] + labels[:offset]:
                    entry = {"cell": cell, "checkpoint": label}
                    if entry in completed:
                        continue
                    title = {
                        "280ep-plus30k": "ACT-280 70k (+30k)",
                        "140ep-plus30k": "ACT-140 50k (+30k)",
                    }.get(label, label)
                    position_label = f"   Position {position}" if fixed_angle else ""
                    title = f"Trial {cell}/{cells}{position_label}   {title}   Autonomous   |   Overhead / wrist"
                    placement = (
                        "Match reference"
                        if ref is not None
                        else (
                            f"Place block in cell {position} at fixed angle"
                            if fixed_angle
                            else "Place block"
                        )
                    )
                    while True:
                        if (root / "stop").exists():
                            raise RuntimeError(
                                "Camera stream stopped. End the session and check the feeds."
                            )
                        good = all(time.perf_counter() - healthy.get(k, 0) < 12 for k in cameras)
                        prompt = (
                            f"{placement}. At cutoff, hands clear: Space to start. Esc to end."
                            if good
                            else "Checking live camera rates..."
                        )
                        key = display(cameras, title, prompt, lines, ref)
                        if key == 27:
                            return
                        if good and key == 32:
                            break
                    # Both live captures just passed the same rate/drop thresholds as preflight.
                    (ARM / ".state/cameras_ok").write_text(f"{time.time():.0f}\n")
                    marker = root / "control-start"
                    marker.unlink(missing_ok=True)
                    finish = root / "finish"
                    finish.unlink(missing_ok=True)
                    for name in ("support-required", "release-supported"):
                        (root / name).unlink(missing_ok=True)
                    decision = None
                    future = pool.submit(
                        run_trial,
                        folder,
                        label,
                        policy_args=["block-to-bowl-checkpoint", str(checkpoints[label])],
                        extra_env={SESSION_ENV: str(root)},
                    )
                    try:
                        while not future.done():
                            prompt = "Loading policy / aligning. Esc to stop."
                            if marker.exists():
                                elapsed = time.perf_counter() - float(marker.read_text())
                                prompt = (
                                    f"Active {elapsed:.0f}s   S skip   {next_label}   Esc stop"
                                    if decision is None
                                    else (
                                        "Returning to measured start. Keep hands clear."
                                        if os.environ.get("SO101_COMPARISON_RETURN") == "true"
                                        and decision in ("s", "n")
                                        else "Ending episode. Keep hands clear."
                                    )
                                )
                            needs_support = (root / "support-required").exists()
                            if needs_support:
                                prompt = "Holding pose. Once arm is physically supported, press H to release torque."
                            key = display(cameras, title, prompt, lines)
                            if needs_support and key in map(ord, "hH"):
                                (root / "release-supported").touch()
                            if marker.exists() and decision is None and key in map(ord, "sSnN"):
                                decision = chr(key).lower()
                                finish.with_suffix(".tmp").write_text(decision)
                                finish.with_suffix(".tmp").replace(finish)
                            if key == 27:
                                if marker.exists() or os.environ.get("SO101_GUIDED_OPENING"):
                                    decision = "end"
                                    finish.with_suffix(".tmp").write_text(decision)
                                    finish.with_suffix(".tmp").replace(finish)
                                else:
                                    (root / "stop").touch()
                                    return
                        try:
                            start = future.result()
                        except RuntimeError:
                            log = folder / label / "rollout.log"
                            detail = log.read_text() if log.is_file() else ""
                            start_refused = any(
                                line.startswith("RuntimeError: ")
                                and line.endswith("outside starting range")
                                for line in detail.splitlines()
                            )
                            if (
                                "RuntimeError: Guided start" not in detail and not start_refused
                            ) or "SOFollower disconnected" not in detail:
                                raise
                            reason = (
                                "Start pose outside range"
                                if start_refused
                                else "Guided start failed"
                            )
                            print(f"{reason}. Arm disconnected. Attempt unscored.", flush=True)
                            while True:
                                key = display(
                                    cameras,
                                    title,
                                    f"{reason}. Arm disconnected. S skip / Esc end",
                                    lines,
                                    ref,
                                )
                                if key == 27:
                                    return
                                if key in map(ord, "sS"):
                                    break
                            (folder / label / "score.json").write_text(
                                json.dumps({"status": "skipped", "reason": reason})
                            )
                            completed.append(entry)
                            pending = session / "completed.tmp"
                            pending.write_text(json.dumps(completed, indent=2))
                            pending.replace(session / "completed.json")
                            continue
                    finally:
                        if not future.done():
                            (root / "stop").touch()
                    ref = start if ref is None else ref
                    attempt = folder / label
                    verify_evidence(attempt)
                    if decision == "end":
                        (attempt / "score.json").write_text(json.dumps({"status": "unscored"}))
                        return
                    if decision == "s":
                        (attempt / "score.json").write_text(json.dumps({"status": "skipped"}))
                    score = dict(
                        first_lift=False, recovery=False, bowl=False, invalid=False, assisted=False
                    )
                    keys = dict(zip(map(ord, "12345"), score, strict=True))
                    key = None
                    while decision != "s" and not score_later:
                        flags = "  ".join(
                            f"{i} {name} [{'Y' if value else '-'}]"
                            for i, (name, value) in enumerate(score.items(), 1)
                        )
                        key = display(
                            cameras, title, flags + "   Enter: save & reset   Esc: end", lines
                        )
                        if key in keys:
                            field = keys[key]
                            score[field] = not score[field]
                        if key == 27:
                            score = {"status": "unscored"}
                            break
                        if key in (10, 13):
                            break
                    if score_later:
                        score = {"status": "unscored"}
                    if decision != "s":
                        (attempt / "score.json").write_text(json.dumps(score, indent=2))
                    completed.append(entry)
                    pending = session / "completed.tmp"
                    pending.write_text(json.dumps(completed, indent=2))
                    pending.replace(session / "completed.json")
                    if key == 27:
                        return
    finally:
        cv2.destroyAllWindows()
