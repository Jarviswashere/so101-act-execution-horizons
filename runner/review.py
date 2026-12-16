"""Inspect one recorded SO-101 trial and its checklist. No robot or camera access.

Python 3.9+ standard library. Only --panel needs OpenCV and NumPy.
"""

import argparse
import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECKLIST = HERE / "TRIAL_CHECKLIST.md"


# Original loader from matched_trial_screen.py.
def checklist_lines():
    return [line.removeprefix("## ").removeprefix("- [ ] ") for line in
            CHECKLIST.read_text().splitlines() if line.startswith(("## ", "- [ ] "))]


def prompts():
    # The original branch for score_later=True and a single checkpoint label.
    lines = checklist_lines()
    return lines[:lines.index("Before resetting")] + [
        "N advances without scoring. Wait for return before resetting.",
        "Place the block for the next episode. Space starts each attempt.",
    ]


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        result = list(csv.DictReader(stream))
    by_id = {(int(r["execute"]), int(r["trial"])): r for r in result}
    expected = {(h, i) for h in (80, 92, 100) for i in range(1, 21)}
    if len(result) != 60 or set(by_id) != expected:
        raise ValueError(f"Missing, duplicate or unexpected trial IDs in {path.name}")
    return by_id


def verify(root):
    """Cross-check the three tables. This does not assign labels from video."""
    trials = rows(root / "trials.csv")
    physical = rows(root / "analysis/physical.csv")
    checks = rows(HERE / "run_checks.csv")
    for (h, i), trial in trials.items():
        check, data = checks[h, i], physical[h, i]
        ref = f"references/trial-{i:02d}.jpg" if h == 100 else ""
        if not (
            check["predict"] == "200"
            and check["reference"] == ref
            and check["operator_end"] == "1"
            and check["return_verified"] == "1"
            and 0 <= float(check["return_max_error"]) <= 3
            and check["runner"] == data["runner"] == trial["runner"] == "unscored"
            and trial["outcome"] == data["outcome"] in ("Placed", "Miss")
            and trial["video"] == f"videos/exec{h}/trial-{i:02d}.mp4"
        ):
            raise ValueError(f"Inconsistent records for {h}, trial {i}")
    return trials, physical, checks


def panel(video, reference, h, number, label, output):
    """Recreate the reference layout using recorded frames, never a live feed."""
    import cv2
    import numpy as np

    reader = cv2.VideoCapture(str(video))
    try:
        ok, live = reader.read()
        if not ok or live.shape[:2] != (360, 960):
            raise ValueError("Expected a 960 x 360 side-by-side frame")
    finally:
        reader.release()

    # Adapted from matched_trial_screen.display. The video already has both panels.
    lines = prompts()
    canvas = np.zeros((445 + 21 * len(lines), 960, 3), np.uint8)
    canvas[40:400] = live
    if reference:
        image = cv2.imread(str(reference))
        if image is None:
            raise FileNotFoundError(reference)
        extra = np.zeros((canvas.shape[0], 240, 3), np.uint8)
        extra[40:220] = cv2.resize(image, (240, 180))
        cv2.putText(extra, "Match this start", (10, 26), 0, .55, (230, 230, 230), 1)
        canvas = np.hstack([canvas, extra])
    title = f"Trial {number}/20   {label}   Autonomous   |   Overhead / wrist"
    placement = "Match reference" if reference else "Place block"
    prompt = f"{placement}. At cutoff, hands clear: Space to start. Esc to end."
    cv2.putText(canvas, title, (10, 27), 0, .65, (250, 250, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, prompt, (10, 429), 0, .52, (80, 230, 255), 1, cv2.LINE_AA)
    for i, line in enumerate(lines):
        color = (100, 230, 255) if line.startswith("Before ") else (230, 230, 230)
        cv2.putText(canvas, line, (10, 452 + 21*i), 0, .53, color, 1, cv2.LINE_AA)

    # Always distinguish this offline reconstruction from a captured screen.
    bar = np.full((46, canvas.shape[1], 3), (74, 53, 22), np.uint8)
    note = f"RECONSTRUCTION    /    Recorded frame 1    /    ACT 200 predicted, {h} executed"
    cv2.putText(bar, note, (12, 30), 0, .65, (255, 255, 255), 1, cv2.LINE_AA)
    ok, png = cv2.imencode(".png", np.vstack((bar, canvas)))
    if not ok:
        raise RuntimeError("Could not generate PNG")
    with output.open("xb") as f:
        f.write(png.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent, help="Dataset folder")
    parser.add_argument("--execute", type=int, choices=[80, 92, 100], default=100)
    parser.add_argument("--trial", type=int, choices=range(1, 21), default=8, metavar="1–20")
    parser.add_argument("--panel", type=Path, help="Create a new PNG from the first video frame")
    parser.add_argument("--verify-videos", action="store_true", help="Check all 60 SHA-256 hashes")
    args = parser.parse_args()
    trials, physical, checks = verify(args.root)
    print("60 trial records agree across all three tables.")
    for h in (80, 92, 100):
        placed = sum(trials[h, i]["outcome"] == "Placed" for i in range(1, 21))
        print(f"200/{h}: {placed}/20 placements by video review")
    key = (args.execute, args.trial)
    trial, data, check = trials[key], physical[key], checks[key]
    print(f"\n200/{args.execute} | trial {args.trial} | {trial['video']}")
    print("Runner:", trial["runner"], "| reviewed outcome:", trial["outcome"])
    print("Placement reference:", check["reference"] or "free placement")
    print("Slow-loop warnings:", data["slow_warnings"], "| limit warnings:", data["clamp_warnings"])
    print("Policy commands:", data["policy_calls"], "| model calls:", data["network_calls"])
    print("Return check: verified | max joint error %.3f" % float(check["return_max_error"]))
    print("\nHistorical screen prompts (offline review only)")
    print(*prompts(), sep="\n")
    if args.verify_videos or args.panel:
        for k, record in trials.items():
            if args.verify_videos or k == key:
                path = args.root / record["video"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                    raise ValueError(f"Video checksum mismatch for {k}")
        print("\nAll 60 video hashes match." if args.verify_videos else "\nVideo hash matches.")
    if args.panel:
        if args.panel.suffix.lower() != ".png":
            parser.error("--panel requires a new .png path")
        reference = HERE / check["reference"] if check["reference"] else None
        panel(args.root / trial["video"], reference, *key, check["checkpoint"], args.panel)
        print("Created", args.panel)


if __name__ == "__main__":
    main()
