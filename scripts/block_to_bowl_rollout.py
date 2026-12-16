"""Recorded ACT rollout with the demonstrated block-to-bowl starting pose."""

import json
import os
import sys
import time
from contextlib import ExitStack, suppress
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import rollout_probe as probe

START = {
    "shoulder_pan.pos": 0,
    "shoulder_lift.pos": -98.35,
    "elbow_flex.pos": 99,
    "wrist_flex.pos": 69.65,
    "wrist_roll.pos": -56.7,
    "gripper.pos": 22.54,
}


def align(robot, read):
    obs = read(robot)
    trial = os.environ.get("SO101_TRIAL_CAMERA_DIR")
    folded = all(abs(START[k] - obs[k]) <= 3 for k in ("shoulder_lift.pos", "elbow_flex.pos"))
    wrist = "wrist_roll.pos"
    wrist_error = abs(START[wrist] - obs[wrist])
    center_wrist = (
        trial
        and folded
        and 25 < wrist_error <= 35
        and getattr(robot.bus, "_camera_wrist_guard", False)
    )
    for joint, target in START.items():
        limit = 30 if joint == "gripper.pos" else 12
        if trial and folded and joint in ("wrist_flex.pos", "wrist_roll.pos"):
            limit = 25
        if center_wrist and joint == wrist:
            limit = 35
        if not abs(target - obs[joint]) <= limit:
            raise RuntimeError(f"{joint} outside starting range")
    command = {k: float(obs[k]) for k in START}
    # Take up excess wrist offset in isolation before moving the other joints.
    for _ in range(120 if center_wrist else 80):
        if trial and any((Path(trial) / name).exists() for name in ("stop", "finish")):
            raise RuntimeError("Start alignment stopped by operator")
        if all(abs(target - obs[k]) <= 2 for k, target in START.items()):
            break
        if center_wrist and abs(START[wrist] - obs[wrist]) <= 24:
            center_wrist = False
        joints = (wrist,) if center_wrist else START
        for k in joints:
            target = START[k]
            command[k] += float(np.clip(target - command[k], -0.5, 0.5))
        if not all(abs(command[k] - obs[k]) <= 5 for k in START):
            raise RuntimeError("Start pose alignment incomplete: tracking error")
        robot.send_action(command.copy())
        time.sleep(0.05)
        obs = read(robot)
    if not all(abs(target - obs[k]) <= 3 for k, target in START.items()):
        raise RuntimeError("Start pose alignment incomplete")
    print("Verified start pose", {k: obs[k] for k in START}, flush=True)
    return obs


def main():
    first_only = "--first-grip-only" in sys.argv
    if first_only:
        from grip_attempt import SingleGrasp

        sys.argv.remove("--first-grip-only")
        single_grasp = SingleGrasp()
    attempt_arg = next((a for a in sys.argv if a.startswith("--grip-attempt-dir=")), None)
    attempt_dir = None
    if first_only and not attempt_arg:
        raise ValueError("First-grip evaluation requires an attempt directory")
    cancelled = False
    finished = False
    if attempt_arg:
        from grip_attempt import GripAttempt
        from lerobot.rollout.strategies.base import BaseStrategy

        attempt_dir = Path(attempt_arg.split("=", 1)[1])
        sys.argv.remove(attempt_arg)
        attempt = GripAttempt()
    correction = "--operator-correction" in sys.argv
    controls = None
    if correction:
        sys.argv.remove("--operator-correction")
        from corrective_controls import CorrectiveControls
        from corrective_handoff import passive_dagger

        controls = CorrectiveControls()
    hover_only = "--hover-only" in sys.argv
    if hover_only:
        sys.argv.remove("--hover-only")
    outward = "--outward" in sys.argv
    if outward:
        sys.argv.remove("--outward")
        if not hover_only:
            raise ValueError("Outward test requires hover-only mode")
    align_hover = "--align-hover" in sys.argv
    if align_hover:
        sys.argv.remove("--align-hover")
        if not hover_only or outward:
            raise ValueError("Choose one hover-only test mode")
    guided = "--camera-guided" in sys.argv
    manual_act = "--manual-act" in sys.argv
    if manual_act:
        sys.argv.remove("--manual-act")
        if guided or not os.environ.get("BLOCK_TO_BOWL_TRIAL_VIDEO"):
            raise ValueError("Manual ACT requires the baseline camera preview")
    staged = "--cell01-staged" in sys.argv
    if staged:
        sys.argv.remove("--cell01-staged")
        if not guided or hover_only or attempt_dir or os.environ.get("BLOCK_TO_BOWL_SECOND_PLAN"):
            raise ValueError("Cell 01 requires a full camera-guided trial")
    if guided:
        if correction:
            raise ValueError("Operator corrections require the baseline approach")
        sys.argv.remove("--camera-guided")
        from block_to_bowl_guidance import KEYS, BowlGuidance
        from lerobot.rollout.strategies.base import BaseStrategy
        from so101_model import SO101Model, load_calibration

        guidance = BowlGuidance(
            SO101Model.load(load_calibration()),
            hover_only=hover_only,
            outward=outward,
            align_hover=(align_hover or not hover_only),
            cell01_staged=staged,
        )
    folder = probe.ARM_DIR / "outputs" / "probe"
    folder.mkdir(parents=True, exist_ok=True)
    mode = (
        "hover-align"
        if align_hover
        else "hover-outward"
        if outward
        else "hover"
        if hover_only
        else "guided"
        if guided
        else "aligned"
    )
    if correction:
        mode = "correction"
    policy_dir = probe.leader_paste.policy_dir_from_argv(sys.argv[1:])
    checkpoint = Path(policy_dir).parent.name if policy_dir else ""
    label = (
        f"act{int(checkpoint) // 1000}k"
        if checkpoint.isdecimal() and int(checkpoint) % 1000 == 0
        else "act"
    )
    file = folder / f"{label}-{mode}-{datetime.now():%Y%m%d_%H%M%S_%f}.mp4"
    if attempt_dir:
        file = attempt_dir / "cameras.mp4"
    trial_video = os.environ.get("BLOCK_TO_BOWL_TRIAL_VIDEO")
    if trial_video:
        if attempt_dir or (guided and not staged) or correction:
            raise ValueError("A trial video override requires a standard rollout")
        file = Path(trial_video)
        if file.exists():
            raise FileExistsError(file)
    camera_session = os.environ.get("SO101_TRIAL_CAMERA_DIR")
    if camera_session and (not trial_video or guided or manual_act or attempt_dir or correction):
        raise ValueError("Shared cameras require a baseline recorded trial")
    can_cancel_video = attempt_dir is not None or trial_video is not None
    writer = None
    read = probe._obs
    next_frame = None

    window = "Trial cameras - overhead (left) and wrist (right)"
    stamps = (-1.0, -1.0)
    stage_frames = []
    final_sample = None
    operator_request = None

    def capture(robot):
        nonlocal next_frame, stamps, cancelled, writer, operator_request
        if writer is None:
            writer = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"mp4v"), 12, (960, 360))
            if not writer.isOpened():
                raise RuntimeError(f"Could not open video {file}")
        obs = align(robot, read) if next_frame is None else read(robot)
        opening_used = file.parent.parent / (file.parent.name + "-opening-started")
        if (
            next_frame is None
            and os.environ.get("SO101_GUIDED_OPENING")
            and not opening_used.exists()
        ):
            root = Path(camera_session)
            opening = json.loads(Path(os.environ["SO101_GUIDED_OPENING"]).read_text())
            stamp = root / "control-start"
            stamp.write_text(str(time.perf_counter()))
            targets = [dict(zip(START, state, strict=True)) for state in opening["states"]]
            # Persist before movement so retries and resumed sessions cannot replay the push.
            opening_used.touch(exist_ok=False)
            last_goal = {k: obs[k] for k in START}
            for index, target in enumerate(targets):
                if (root / "finish").exists():
                    break
                for _ in range(24):
                    if (root / "stop").exists():
                        raise RuntimeError("Operator stopped guided start")
                    if (root / "finish").exists():
                        break
                    if not all(abs(target[k] - obs[k]) <= 8 for k in START):
                        raise RuntimeError("Guided start tracking error exceeded 8 joint units")
                    goal = {
                        k: last_goal[k] + float(np.clip(target[k] - last_goal[k], -4, 4))
                        for k in START
                    }
                    if not all(abs(goal[k] - obs[k]) <= 8 for k in START):
                        raise RuntimeError("Guided start command outside tracking range")
                    robot.send_action(goal)
                    last_goal = goal
                    time.sleep(1 / 24)
                    obs = read(robot)
                    if goal != target:
                        continue
                    # Stream demonstration samples while the arm can track the next one.
                    # Only the final handoff requires settling at a particular pose.
                    if index + 1 < len(targets):
                        if all(abs(targets[index + 1][k] - obs[k]) <= 8 for k in START):
                            break
                    elif all(abs(target[k] - obs[k]) <= 5 for k in START):
                        break
                else:
                    raise RuntimeError(f"Guided start waypoint timed out at sample {index}")
            if not (root / "finish").exists() and any(abs(target[k] - obs[k]) > 5 for k in START):
                raise RuntimeError("Guided start did not reach handoff pose")
            print("Guided start ended, measured handoff", {k: obs[k] for k in START}, flush=True)
        if controls is not None:
            controls.observe_grasp(obs)
        if guided:
            # Pair each image with its actual capture timestamp, atomically.
            times = []
            for key in ("scene", "wrist"):
                camera = robot.cameras[key]
                with camera.frame_lock:
                    obs[key] = camera.latest_frame
                    times.append(camera.latest_timestamp)
            stamps = tuple(times)
        now = time.monotonic()
        if next_frame is None or now >= next_frame:
            scene = cv2.resize(obs["scene"], (480, 360))
            wrist = cv2.resize(obs["wrist"], (480, 270))
            wrist = cv2.copyMakeBorder(wrist, 45, 45, 0, 0, cv2.BORDER_CONSTANT)
            frame = cv2.cvtColor(np.hstack((scene, wrist)), cv2.COLOR_RGB2BGR)
            if staged or manual_act:
                cv2.putText(
                    frame,
                    guidance.phase if staged else "ACT only",
                    (490, 29),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    "S skip   R restart   Esc stop",
                    (490, 346),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            writer.write(frame)
            if camera_session:
                cancelled = (Path(camera_session) / "stop").exists()
            elif controls is None:
                if (
                    can_cancel_video
                    and next_frame is not None
                    and cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
                ):
                    cancelled = True
                    return obs
                cv2.imshow(window, frame)
                key = cv2.waitKey(1)
                if (staged or manual_act) and operator_request is None:
                    if key in (ord("s"), ord("S")):
                        operator_request = "skip"
                    elif key in (ord("r"), ord("R")):
                        operator_request = "restart"
                if can_cancel_video and (
                    key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
                ):
                    cancelled = True
            else:
                controls.display(frame, window)
            next_frame = now + 0.078
        return obs

    try:
        with ExitStack() as stack:
            if camera_session:
                from trial_camera_session import session_camera_factory

                stack.enter_context(
                    patch.object(
                        probe.so_follower, "make_cameras_from_configs", session_camera_factory
                    )
                )
            if controls is not None:
                stack.enter_context(controls.listen())
                stack.enter_context(passive_dagger())
            stack.enter_context(patch.object(probe, "_obs", capture))
            if trial_video:
                from lerobot.rollout.strategies.base import BaseStrategy

                if os.environ.get("SO101_COMPARISON_RETURN") == "true":
                    original_return = BaseStrategy._return_to_initial_position

                    def measured_return(hw):
                        original_return(hw)
                        # Sample while torque is still on, before the disconnect.
                        for _ in range(16):
                            obs = hw.robot_wrapper.get_observation()
                            measured = {k: float(obs[k]) for k in START}
                            error = max(abs(measured[k] - hw.initial_position[k]) for k in START)
                            if error <= 3:
                                break
                            time.sleep(0.05)
                        result = dict(
                            start=hw.initial_position,
                            returned=measured,
                            max_error=error,
                            verified=error <= 3,
                        )
                        (file.parent / "return-pose.json").write_text(json.dumps(result))
                        print("Measured return", result, flush=True)

                    stack.enter_context(
                        patch.object(
                            BaseStrategy,
                            "_return_to_initial_position",
                            staticmethod(measured_return),
                        )
                    )
                original_trial_run = BaseStrategy.run

                def trial_run(strategy, ctx):
                    if camera_session:
                        marker = Path(camera_session) / "control-start"
                        tmp = marker.with_suffix(".tmp")
                        tmp.write_text(str(time.perf_counter()))
                        tmp.replace(marker)
                    process = ctx.processors.robot_action_processor

                    def stop_on_cancel(item):
                        if cancelled:
                            ctx.runtime.cfg.return_to_initial_position = False
                            raise RuntimeError("Trial stopped in camera preview")
                        if camera_session and (Path(camera_session) / "finish").exists():
                            finish = Path(camera_session) / "finish"
                            powered_return = (
                                os.environ.get("SO101_COMPARISON_RETURN") == "true"
                                and not os.environ.get("SO101_GUIDED_OPENING")
                                and finish.read_text() in ("r", "s", "n")
                            )
                            if powered_return:
                                ctx.runtime.cfg.return_to_initial_position = True
                            else:
                                # Keep the existing servo targets powered at the measured stop pose.
                                # Terminate only after the operator confirms external support.
                                root = Path(camera_session)
                                if not (root / "release-supported").exists():
                                    if not (root / "support-required").exists():
                                        (root / "support-required").touch()
                                    if not hasattr(stop_on_cancel, "hold"):
                                        stop_on_cancel.hold = {k: float(item[1][k]) for k in START}
                                    return stop_on_cancel.hold.copy()
                            if not ctx.runtime.shutdown_event.is_set():
                                print("Operator ended episode", flush=True)
                            ctx.runtime.shutdown_event.set()
                            return {k: item[1][k] for k in START}
                        if manual_act and operator_request:
                            ctx.runtime.shutdown_event.set()
                            return {k: item[1][k] for k in START}
                        return process(item)

                    with patch.object(ctx.processors, "robot_action_processor", stop_on_cancel):
                        capture_dir = os.environ.get("BLOCK_TO_BOWL_SECOND_PLAN")
                        if capture_dir:
                            from second_plan_capture import run_capture

                            run_capture(
                                original_trial_run,
                                strategy,
                                ctx,
                                capture_dir,
                                match_brightness=os.environ.get("BLOCK_TO_BOWL_MATCH_BRIGHTNESS")
                                == "1",
                            )
                        elif os.environ.get("BLOCK_TO_BOWL_MATCH_BRIGHTNESS") == "1":
                            from second_plan_capture import CAMERA_GAINS, adjust_brightness

                            engine = ctx.policy.inference
                            get_action = engine.get_action

                            def adjusted_action(frame):
                                return get_action(adjust_brightness(frame))

                            print(f"Full rollout policy RGB gains: {CAMERA_GAINS}", flush=True)
                            with patch.object(engine, "get_action", adjusted_action):
                                original_trial_run(strategy, ctx)
                        else:
                            original_trial_run(strategy, ctx)

                def guarded_trial_run(strategy, ctx):
                    try:
                        return trial_run(strategy, ctx)
                    except BaseException:
                        ctx.runtime.cfg.return_to_initial_position = False
                        raise

                stack.enter_context(
                    patch.object(
                        BaseStrategy, "run", guarded_trial_run if camera_session else trial_run
                    )
                )
            if attempt_dir:
                original_run = BaseStrategy.run

                class EmptyGrip(Exception):
                    pass

                class Regrasp(Exception):
                    pass

                def attempt_run(strategy, ctx):
                    nonlocal finished
                    process = ctx.processors.robot_action_processor

                    def monitored_action(item):
                        if cancelled:
                            raise RuntimeError("Batch stopped in camera preview")
                        proposed = process(item)
                        attempt.observe(
                            time.monotonic(), proposed["gripper.pos"], item[1]["gripper.pos"]
                        )
                        if first_only and single_grasp.would_regrasp(proposed["gripper.pos"]):
                            raise Regrasp
                        if not first_only and attempt.result == "empty":
                            raise EmptyGrip
                        return proposed

                    with patch.object(ctx.processors, "robot_action_processor", monitored_action):
                        try:
                            original_run(strategy, ctx)
                        except EmptyGrip:
                            print(
                                f"Empty grip at {attempt.opening:.1f}. Returning to start.",
                                flush=True,
                            )
                        except Regrasp:
                            print("First-grip trial ended before a second closure.", flush=True)
                        if ctx.runtime.shutdown_event.is_set():
                            raise RuntimeError("Batch interrupted")
                        finished = True

                stack.enter_context(patch.object(BaseStrategy, "run", attempt_run))
            if guided:
                original_run = BaseStrategy.run

                def guided_run(strategy, ctx):
                    process = ctx.processors.robot_action_processor

                    def guided_action(item):
                        nonlocal final_sample
                        proposed = process(item)
                        obs = item[1]
                        state = np.array([obs[k] for k in KEYS])
                        goal = np.array([proposed[k] for k in KEYS])
                        previous = guidance.phase
                        if staged and operator_request:
                            guidance.enter("operator " + operator_request)
                            cmd = state.copy()
                            ctx.runtime.shutdown_event.set()
                        else:
                            cmd = guidance.step(
                                state, goal, obs["scene"], obs["wrist"], stamps, time.perf_counter()
                            )
                        if staged:
                            final_sample = (
                                {
                                    "from": previous,
                                    "to": guidance.phase,
                                    "t_s": time.perf_counter() - probe.T0,
                                    "present": dict(zip(KEYS, state.tolist(), strict=True)),
                                    "act": dict(zip(KEYS, goal.tolist(), strict=True)),
                                    "command": dict(zip(KEYS, cmd.tolist(), strict=True)),
                                },
                                obs["scene"],
                                obs["wrist"],
                            )
                            if not stage_frames or guidance.phase != previous:
                                stage_frames.append(final_sample)
                        if guidance.phase != previous:
                            print(f"Pickup: {previous} -> {guidance.phase}", flush=True)
                            if guidance.phase in (
                                "done",
                                "empty grasp",
                                "lost grasp",
                                "hover stopped",
                                "hover complete",
                            ):
                                ctx.runtime.shutdown_event.set()
                            elif not staged or guidance.phase == "approach":
                                ctx.policy.policy.reset()
                        return dict(zip(KEYS, cmd.tolist(), strict=True))

                    with patch.object(ctx.processors, "robot_action_processor", guided_action):
                        return original_run(strategy, ctx)

                stack.enter_context(patch.object(BaseStrategy, "run", guided_run))
            probe.main()
            if camera_session and (Path(camera_session) / "finish").exists():
                from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

                follower = SO101Follower(
                    SO101FollowerConfig(
                        port=os.environ["FOLLOWER_PORT"],
                        id=os.environ["FOLLOWER_ID"],
                        use_degrees=False,
                    )
                )
                samples = []
                try:
                    follower.bus.connect()
                    for _ in range(31):
                        sample = follower.bus.sync_read("Present_Position")
                        samples.append(dict(t=time.monotonic(), joints=sample))
                        time.sleep(0.1)
                finally:
                    if follower.bus.is_connected:
                        follower.bus.disconnect(disable_torque=False)
                    (file.parent / "post-stop-joints.json").write_text(
                        json.dumps(
                            {"last_control_observation": probe.LAST_PRESENT, "samples": samples}
                        )
                    )
            if attempt_dir:
                if cancelled or not finished or attempt.started is None:
                    raise RuntimeError("Attempt interrupted")
                (attempt_dir / "grip.json").write_text(
                    json.dumps(
                        {
                            "result": attempt.result,
                            "median_opening": attempt.opening,
                            "window_samples": len(attempt.samples),
                        }
                    )
                    + "\n"
                )
    finally:
        if writer is not None:
            writer.release()
        if next_frame is not None and not camera_session:
            with suppress(cv2.error):
                cv2.destroyWindow(window)
        if guided:
            print(f"Final pickup phase: {guidance.phase}", flush=True)
        if manual_act:
            print(f"Final pickup phase: operator {operator_request or 'stop'}", flush=True)
        if staged and stage_frames:
            if stage_frames[-1] is not final_sample:
                stage_frames.append(final_sample)
            for i, (event, scene, wrist) in enumerate(stage_frames):
                for name, rgb in (("scene", scene), ("wrist", wrist)):
                    filename = f"{i:02d}-{name}.png"
                    if not cv2.imwrite(
                        str(file.parent / filename), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    ):
                        raise OSError(f"Could not save stage frame {filename}")
                    event[name] = filename
            (file.parent / "stages.json").write_text(
                json.dumps([s[0] for s in stage_frames], indent=2)
            )


if __name__ == "__main__":
    main()
