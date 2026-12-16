"""Passive six-joint leader control for SO-101 DAgger correction windows."""

from contextlib import ExitStack, contextmanager
from math import isfinite
from unittest.mock import patch

from so101_model import JOINTS

KEYS = tuple(f"{joint}.pos" for joint in JOINTS)
# Per-frame change of the supporting target in normalized position units.
# The follower additionally enforces its own present-to-goal and wrist limits.
CORRECTION_STEP = 2.0


def positions(values):
    result = {key: float(values[key]) for key in KEYS}
    if not all(isfinite(value) for value in result.values()):
        raise ValueError("Invalid joint position during corrective handoff")
    return result


class PassiveClutch:
    """Incremental mapping drops excess leader travel at a joint or step limit."""

    def __init__(self, leader_calibration, follower_calibration):
        self.scale = {}
        for joint, key in zip(JOINTS, KEYS, strict=True):
            source = leader_calibration[joint]
            dest = follower_calibration[joint]
            source_span = source.range_max - source.range_min
            dest_span = dest.range_max - dest.range_min
            if min(source_span, dest_span) <= 0:
                raise ValueError(f"Invalid calibration span for {joint}")
            self.scale[key] = source_span / dest_span
        self.previous_leader = None
        self.sent = None

    def engage(self, supported_goal):
        self.sent = positions(supported_goal)
        self.previous_leader = None

    def command(self, leader):
        leader = positions(leader)
        if self.sent is None:
            raise RuntimeError("Correction started without a follower hold target")
        cmd = self.sent.copy()
        if self.previous_leader is not None:
            for key in KEYS:
                delta = (leader[key] - self.previous_leader[key]) * self.scale[key]
                delta = max(-CORRECTION_STEP, min(CORRECTION_STEP, delta))
                minimum = 0 if key == "gripper.pos" else -100
                cmd[key] = max(minimum, min(100, cmd[key] + delta))
        self.previous_leader = leader
        return cmd


@contextmanager
def passive_dagger():
    """Bind only the corrections-only loop; native dataset and key handling remain active."""
    from lerobot.rollout.strategies import dagger

    original = dagger.DAggerStrategy._run_corrections_only

    def run(strategy, ctx):
        robot = ctx.hardware.robot_wrapper
        follower = robot.inner
        leader = ctx.hardware.teleop
        if leader.config.use_degrees or follower.config.use_degrees:
            raise ValueError("Passive correction requires normalized SO-101 positions")
        if follower.config.max_relative_target is None:
            raise ValueError("Passive correction requires the follower relative target limit")
        clutch = PassiveClutch(leader.calibration, follower.calibration)
        leader.disable_torque()
        for joint in JOINTS:
            if leader.bus.read("Torque_Enable", joint, normalize=False, num_retry=3) != 0:
                raise RuntimeError(f"Leader {joint} torque is still on")
        send = robot.send_action
        process = ctx.processors.teleop_action_processor
        build_frame = dagger.build_dataset_frame
        phase = dagger.DAggerPhase.AUTONOMOUS

        def transition(old, new, engine, interpolator, ctx, previous):
            nonlocal phase
            if new == dagger.DAggerPhase.PAUSED and old == dagger.DAggerPhase.AUTONOMOUS:
                engine.pause()
            if new in (dagger.DAggerPhase.PAUSED, dagger.DAggerPhase.CORRECTING):
                # prev_action is ACT's request upstream of the physical wrist/step
                # clamps. Capture the actual position registers at each handoff.
                raw = follower.bus.sync_read("Goal_Position", num_retry=3)
                clutch.engage({key: raw[joint] for joint, key in zip(JOINTS, KEYS, strict=True)})
            elif new == dagger.DAggerPhase.AUTONOMOUS:
                interpolator.reset()
                engine.reset()
                engine.resume()
            phase = new

        def mapped(transition):
            return clutch.command(process(transition))

        def send_target(request):
            target = clutch.sent if phase == dagger.DAggerPhase.PAUSED else request
            sent = send(target)
            clutch.sent = positions(sent)
            return sent

        def frame(features, values, prefix):
            if prefix == dagger.ACTION and phase == dagger.DAggerPhase.CORRECTING:
                # DAgger builds this frame after send_action. Store the accepted
                # follower target, including any hardware-side safety clamp.
                values = clutch.sent
            return build_frame(features, values, prefix)

        with ExitStack() as stack:
            stack.enter_context(patch.object(strategy, "_apply_transition", transition))
            stack.enter_context(patch.object(robot, "send_action", send_target))
            stack.enter_context(patch.object(ctx.processors, "teleop_action_processor", mapped))
            stack.enter_context(patch.object(dagger, "build_dataset_frame", frame))
            return original(strategy, ctx)

    def reject_continuous(*args):
        raise ValueError("Passive corrective recording requires strategy.record_autonomous=false")

    with ExitStack() as stack:
        stack.enter_context(patch.object(dagger.DAggerStrategy, "_run_corrections_only", run))
        stack.enter_context(
            patch.object(dagger.DAggerStrategy, "_run_continuous", reject_continuous)
        )
        yield
