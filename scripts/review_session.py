"""Create a separate annotation sheet from a completed or partial session."""

import argparse
import csv
import json
from pathlib import Path


def collect(session):
    schedule = json.loads((session / "schedule.json").read_text())
    completed = json.loads((session / "completed.json").read_text())
    result = []
    for entry in completed:
        i = entry["cell"]
        folder = session / f"cell-{i:02d}" / entry["checkpoint"]
        status = json.loads((folder / "score.json").read_text())["status"]
        video = folder / "cameras.mp4"
        row = dict(
            trial=i,
            execute=schedule["execute"],
            runner=status,
            video=str(video.relative_to(session)) if video.exists() else "",
            first_grasp="",
            recovery="",
            placement="",
            notes="",
        )
        if status == "unscored":
            if not video.exists():
                raise ValueError(f"Missing video for trial {i}")
            with (folder / "telemetry.csv").open() as f:
                stamps = [float(r["t_s"]) for r in csv.DictReader(f)]
            if len(stamps) < 2 or any(a > b for a, b in zip(stamps, stamps[1:], strict=False)):
                raise ValueError(f"Invalid telemetry for trial {i}")
            row["all_sends"] = len(stamps)
            row["recorded_span_s"] = round(stamps[-1] - stamps[0], 4)
        result.append(row)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("session", type=Path)
    args = ap.parse_args()
    rows = collect(args.session)
    with (args.session / "review.csv").open("x", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames="trial execute runner video first_grasp recovery placement notes all_sends recorded_span_s".split(),
        )
        w.writeheader()
        w.writerows(rows)
    print(
        "Created review.csv for",
        len(rows),
        "logged slots. Review videos before assigning outcomes.",
    )


if __name__ == "__main__":
    main()
