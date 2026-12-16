"""Replay the recorded starts through a local ACT policy without issuing robot commands."""

import argparse
import csv
import json
import os
from pathlib import Path

import av
import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from ghost_plan import Planner
from so101_model import SO101Model, load_calibration

FPS = 24
ROOT = Path(__file__).resolve().parents[1]


def decode(path, start_frame, count):
    result = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        seek = int(start_frame / FPS / stream.time_base)
        container.seek(seek, stream=stream, backward=True)
        for frame in container.decode(stream):
            frame_index = round(frame.pts * stream.time_base * FPS)
            if frame_index < start_frame:
                continue
            assert frame_index == start_frame + len(result), (path, frame_index)
            result.append(frame.to_ndarray(format="rgb24"))
            if len(result) == count:
                return result
    raise ValueError(f"Incomplete video window in {path}")


def score(chunk, actual, frame, target, model):
    p = chunk[:100]
    if p.shape != (100, 6) or not np.isfinite(p).all():
        raise ValueError("Invalid prediction")
    reference = model.tcp(actual[target])
    jaw = p[:, -1]
    hit = next(
        (
            i
            for i in range(1, len(jaw) - 2)
            if jaw[i - 1] >= 22
            and np.all(jaw[i : i + 3] < 22)
            and model.tcp(p[i])[2] <= reference[2] + 0.04
        ),
        None,
    )
    dt = None if hit is None else (frame + hit - target) / FPS
    dist = None if hit is None else float(np.linalg.norm(model.tcp(p[hit]) - reference) * 1000)
    return dict(
        close_index=hit,
        error_mm=dist,
        error_s=dt,
        passed=int(dt is not None and abs(dt) <= 0.75 and dist <= 20),
        action_mae=float(np.abs(p - actual[frame : frame + 100]).mean()),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    ap.add_argument("--limit", type=int, choices=range(1, 241), metavar="1..240", default=240)
    args = ap.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    torch.set_num_threads(4)
    model = SO101Model.load(load_calibration(args.calibration))
    src = args.dataset
    info = json.loads((src / "meta/info.json").read_text())
    if info["fps"] != FPS:
        raise ValueError("Expected the original 24 Hz dataset")
    meta = {r["episode_index"]: r for r in pq.read_table(src / "meta/episodes").to_pylist()}
    with (ROOT / "analysis/replay.csv").open() as f:
        rows = [
            {k: int(r[k]) for k in ("episode", "frame", "reference_frame", "cell")}
            for r in csv.DictReader(f)
            if r["step"] == "64000"
        ][: args.limit]
    planner = Planner(str(args.checkpoint.resolve()), device=args.device)
    files = ds.dataset(src / "data", format="parquet")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        for index, r in enumerate(rows):
            ep, frame, target = r["episode"], r["frame"], r["reference_frame"]
            m = meta[ep]
            tab = files.to_table(
                columns=["frame_index", "observation.state", "action"],
                filter=ds.field("episode_index") == ep,
            ).sort_by("frame_index")
            if tab["frame_index"].to_pylist() != list(range(len(tab))):
                raise ValueError("Episode frame mismatch")
            state = np.asarray(tab["observation.state"][frame].as_py(), np.float32)
            actual = np.asarray(tab["action"].to_pylist(), np.float32)
            images = {}
            for cam in ("observation.images.scene", "observation.images.wrist"):
                prefix = f"videos/{cam}/"
                path = src / info["video_path"].format(
                    video_key=cam,
                    chunk_index=m[prefix + "chunk_index"],
                    file_index=m[prefix + "file_index"],
                )
                images[cam.split(".")[-1]] = decode(
                    path, round(FPS * m[prefix + "from_timestamp"]) + frame, 1
                )[0]
            planner.policy.reset()
            result = {**r, **score(planner.plan(state, images), actual, frame, target, model)}
            if index == 0:
                writer = csv.DictWriter(f, fieldnames=result.keys())
                writer.writeheader()
            writer.writerow(result)
            f.flush()
    print("Wrote", len(rows), "offline windows to", args.output)


if __name__ == "__main__":
    main()
