"""Operator-controlled SO-101 evaluation. Offline checks never open devices."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = (80, 92, 100)
CELLS = list(range(1, 21))


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def policy_view(source, dest, n):
    """Create a local config overlay, never edit or upload the parent."""
    cfg = json.loads((source / "config.json").read_text())
    if n not in STEPS or (
        cfg.get("type"),
        cfg.get("chunk_size"),
        cfg.get("n_action_steps"),
        cfg.get("temporal_ensemble_coeff"),
    ) != ("act", 200, 100, None):
        raise ValueError(
            "Expected ACT 200/100 with ensembling off and a supported execution interval"
        )
    spec = json.loads((ROOT / "config/policy.example.json").read_text())
    for field in ("input_features", "output_features"):
        if cfg[field] != spec[field]:
            raise ValueError("Incompatible " + field)
    files = [
        source / name
        for name in ("model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json")
    ]
    files += sorted(source.glob("policy_*.safetensors"))
    if not all(f.is_file() for f in files):
        raise FileNotFoundError("Missing checkpoint or processor files")
    dest.mkdir()
    for f in files:
        (dest / f.name).symlink_to(f.resolve(strict=True))
    cfg["n_action_steps"] = n
    save(dest / "config.json", cfg)
    return {f.name: digest(f) for f in [source / "config.json", *files]}


def queue_test(view, n, device):
    import torch
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    model = ACTPolicy.from_pretrained(str(view)).to(device).eval()
    pre, post = make_pre_post_processors(
        model.config,
        pretrained_path=str(view),
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": device}},
    )
    with torch.inference_mode():
        obs = pre({k: torch.zeros(v.shape) for k, v in model.config.input_features.items()})
        y = post(model.select_action(obs))
        left = len(model._action_queue)
        if left != n - 1 or y.numel() != 6 or not torch.isfinite(y).all():
            raise RuntimeError("ACT synthetic queue check failed")
    print(f"200/{n}: six finite outputs, {left} queued ({device})", flush=True)


def reference_files(session, hashes):
    schedule = json.loads((session / "schedule.json").read_text())
    if schedule["execute"] != 80 or schedule["hashes"] != hashes:
        raise ValueError("Use a completed 80-step batch from the same checkpoint")
    paths = {i: session / f"cell-{i:02d}" / schedule["label"] / "overhead-start.jpg" for i in CELLS}
    if not all(p.is_file() for p in paths.values()) or len(resume_state(session, schedule)) != 20:
        raise ValueError("Need all 20 start images and completed trials")
    return paths


def resume_state(session, schedule):
    path = session / "completed.json"
    done = json.loads(path.read_text()) if path.exists() else []
    expected = [dict(cell=i, checkpoint=schedule["label"]) for i in CELLS]
    if done != expected[: len(done)]:
        raise ValueError("Non-contiguous or mismatched completion list")
    for row in done:
        if not (session / f"cell-{row['cell']:02d}" / row["checkpoint"] / "score.json").is_file():
            raise ValueError("Missing completion evidence")
    return done


def prepare(session, schedule, resume):
    if resume:
        if json.loads((session / "schedule.json").read_text()) != schedule:
            raise ValueError("Schedule or checkpoint changed")
        done = resume_state(session, schedule)
        if len(done) == 20:
            raise ValueError("Session already complete")
        cell = session / f"cell-{len(done) + 1:02d}"
        if cell.exists():
            log = cell / schedule["label"] / "rollout.log"
            if not log.is_file() or "SOFollower disconnected" not in log.read_text():
                raise ValueError("No disconnect record. Inspect the interrupted run manually.")
            cell.rename(session / datetime.now().strftime("interrupted-%Y%m%d-%H%M%S-%f"))
        return done
    session.mkdir(parents=True)
    save(session / "schedule.json", schedule)
    save(session / "trial-positions.yaml", CELLS)
    (session / "placement-mode.txt").write_text(schedule["placement"] + "\n")
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--execute", required=True, type=int, choices=STEPS)
    ap.add_argument(
        "--live", action="store_true", help="Connect calibrated hardware after confirmation"
    )
    ap.add_argument(
        "--device",
        choices=("cpu", "mps"),
        default="cpu",
        help="Offline check device. Live uses MPS.",
    )
    ap.add_argument(
        "--references", type=Path, help="Completed 80-step batch for the 100-step condition"
    )
    ap.add_argument("--resume", type=Path)
    args = ap.parse_args()
    if not __debug__:
        ap.error("Do not use optimized Python")
    n = args.execute
    if args.live and (n == 100) != bool(args.references):
        ap.error("Only live 100 requires --references")
    if not args.live and (args.references or args.resume):
        ap.error("Session flags require --live")
    os.environ["HF_HUB_OFFLINE"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        view = Path(tmp) / "policy"
        hashes = policy_view(args.checkpoint.resolve(), view, n)
        print("Weights SHA-256:", hashes["model.safetensors"], flush=True)
        queue_test(view, n, "mps" if args.live else args.device)
        if not args.live:
            return
        if sys.platform != "darwin":
            ap.error("Live protocol targets macOS")
        if (
            not os.getenv("FOLLOWER_ID")
            or not os.getenv("FOLLOWER_PORT")
            or not Path(os.environ["FOLLOWER_PORT"]).exists()
        ):
            ap.error("Set FOLLOWER_ID and FOLLOWER_PORT for your calibrated follower")
        from rig import envelope
        from so101_model import load_calibration

        wrist = envelope(os.environ["FOLLOWER_ID"])
        calibration = load_calibration()
        if calibration["wrist_roll"]["homing_offset"] != wrist[1]:
            ap.error("Wrist calibration mismatch")
        from matched_trial_screen import run_session
        from run_comparison import check_camera_stamp, run_trial

        refs = reference_files(args.references.resolve(), hashes) if args.references else None
        label = f"ACT-exec{n}"
        schedule = dict(
            label=label,
            wrist_profile=list(wrist),
            calibration_hash=hashlib.sha256(
                json.dumps(calibration, sort_keys=True).encode()
            ).hexdigest(),
            hashes=hashes,
            predict=200,
            execute=n,
            episodes=CELLS,
            placement="matched 200/80" if refs else "free",
            references={str(i): str(p) for i, p in (refs or {}).items()},
            retries=False,
            score_later=True,
            local_hd=True,
        )
        session = (
            args.resume.resolve()
            if args.resume
            else ROOT / "outputs" / datetime.now().strftime(f"%Y%m%d-%H%M%S-exec{n}")
        )
        for name in (
            "SO101_PLACEMENT_REFERENCES",
            "SO101_GUIDED_OPENING",
            "BLOCK_TO_BOWL_SECOND_PLAN",
            "BLOCK_TO_BOWL_MATCH_BRIGHTNESS",
            "WRIST_CAMERA_FIRST",
        ):
            os.environ.pop(name, None)
        os.environ.update(SO101_COMPARISON_RETURN="true", TRIAL_PYTHON=sys.executable)
        if (
            input(
                "Live motion and powered return. Calibrated, area clear, physical cutoff in reach? Type READY: "
            )
            != "READY"
        ):
            raise SystemExit("Cancelled")
        (ROOT / ".state").mkdir(exist_ok=True)
        check_camera_stamp()
        done = prepare(session, schedule, bool(args.resume))
        print(session, flush=True)
        run_session(
            session,
            20,
            [label],
            {label: view},
            done,
            False,
            run_trial,
            reference_positions=CELLS,
            reference_images=refs,
            score_later=True,
            local_hd=True,
        )


if __name__ == "__main__":
    main()
