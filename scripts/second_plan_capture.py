"""Capture ACT's second synchronous plan without returning it to the action queue."""

import csv
import json
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

CAMERA_GAINS = {"scene": 0.917, "wrist": 0.495}
_GAIN_TABLES = {
    cam: np.rint(np.arange(256, dtype=np.float32) * gain).astype(np.uint8)
    for cam, gain in CAMERA_GAINS.items()
}


def adjust_brightness(frame):
    adjusted = frame.copy()
    for cam, table in _GAIN_TABLES.items():
        key = f"observation.images.{cam}"
        adjusted[key] = cv2.LUT(frame[key], table)
    return adjusted


class SecondPlanCaptured(Exception):
    pass


def run_capture(run, strategy, ctx, folder, *, match_brightness=False):
    cfg = ctx.runtime.cfg
    cfg.return_to_initial_position = False
    policy = ctx.policy.policy
    engine = ctx.policy.inference
    robot = ctx.hardware.robot_wrapper
    if (
        policy.config.chunk_size,
        policy.config.n_action_steps,
        policy.config.temporal_ensemble_coeff,
        cfg.interpolation_multiplier,
    ) != (100, 100, None, 1):
        raise ValueError("Expected 100 queued ACT actions and no interpolation")
    folder = Path(folder)
    features = ctx.data.dataset_features
    keys = features["action"]["names"]
    state_keys = features["observation.state"]["names"]
    raw_get = engine.get_action
    raw_predict = policy.predict_action_chunk
    raw_send = robot.send_action
    sent = queries = 0
    raw_obs = None
    obs = None
    observed_at = None
    captured = {}

    def get_action(frame):
        nonlocal obs, raw_obs, observed_at
        observed_at = time.monotonic_ns()
        raw_obs = frame
        obs = adjust_brightness(frame) if match_brightness else frame
        return raw_get(obs)

    def send(action):
        nonlocal sent
        if sent >= 100 or queries != 1:
            raise RuntimeError("Blocked a command outside the first plan")
        result = raw_send(action)
        sent += 1
        return result

    def predict(batch):
        nonlocal queries
        queries += 1
        chunk = raw_predict(batch)
        if queries == 1:
            return chunk
        if queries != 2 or sent != 100 or obs is None or tuple(chunk.shape) != (1, 100, 6):
            raise RuntimeError("Unexpected second-query boundary")
        for camera in ("scene", "wrist"):
            rgb = obs[f"observation.images.{camera}"]
            shape = (480, 640, 3) if camera == "scene" else (720, 1280, 3)
            if rgb.shape != shape or rgb.dtype != np.uint8:
                raise ValueError(f"Unexpected {camera} input format")
            captured[camera] = rgb.copy()
            if match_brightness:
                captured[camera + "-raw"] = raw_obs[f"observation.images.{camera}"].copy()
        captured["state"] = obs["observation.state"].copy()
        captured["normalized"] = chunk[0].detach().cpu().numpy().copy()
        captured["targets"] = ctx.policy.postprocessor(chunk[0].detach().clone()).cpu().numpy()
        raise SecondPlanCaptured

    with ExitStack() as stack:
        stack.enter_context(patch.object(engine, "get_action", get_action))
        stack.enter_context(patch.object(policy, "predict_action_chunk", predict))
        stack.enter_context(patch.object(robot, "send_action", send))
        try:
            run(strategy, ctx)
        except SecondPlanCaptured:
            pass
        else:
            raise RuntimeError("Run ended before the second plan was captured")

    targets = captured["targets"]
    if targets.shape != (100, len(keys)) or not np.isfinite(targets).all():
        raise ValueError("Invalid action targets")
    images = (
        ("scene", "wrist", "scene-raw", "wrist-raw") if match_brightness else ("scene", "wrist")
    )
    for camera in images:
        bgr = cv2.cvtColor(captured[camera], cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(folder / f"{camera}.png"), bgr):
            raise OSError(f"Could not save {camera}")
    np.save(folder / "normalized-model-output.npy", captured["normalized"])
    with (folder / "predicted-actions.csv").open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "seconds_into_plan", *keys])
        for i, row in enumerate(targets):
            writer.writerow([i, i / cfg.fps, *row.tolist()])
    metadata = dict(
        plan_number=queries,
        first_plan_policy_commands_sent=sent,
        second_plan_policy_commands_sent=0,
        fps=cfg.fps,
        query_observation_monotonic_ns=observed_at,
        checkpoint=str(cfg.policy.pretrained_path),
        joint_readings=dict(zip(state_keys, captured["state"].tolist(), strict=True)),
        units="calibrated follower positions, body -100..100, gripper 0..100; pre-clamp targets",
    )
    if match_brightness:
        metadata["policy_rgb_gains"] = CAMERA_GAINS
    (folder / "observation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        "Captured second ACT plan. 100 first-plan commands sent; second plan was never queued.",
        flush=True,
    )
