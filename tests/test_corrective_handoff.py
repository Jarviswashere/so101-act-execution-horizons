"""Hardware-free regression checks for the local, passive SO-101 clutch."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from corrective_handoff import JOINTS, KEYS, PassiveClutch, passive_dagger


def calibration(span):
    return {j: SimpleNamespace(range_min=100, range_max=span + 100) for j in JOINTS}


class PassiveHandoffTests(unittest.TestCase):
    def test_relative_mapping_of_all_six_joints_and_no_backlog(self):
        clutch = PassiveClutch(calibration(2000), calibration(1000))
        original = dict.fromkeys(KEYS, 35.0)
        leader = dict.fromkeys(KEYS, -40.0)
        leader["gripper.pos"] = 55.0
        clutch.engage(original)
        self.assertEqual(clutch.command(leader), original)
        moved = {k: v + 0.5 for k, v in leader.items()}
        self.assertEqual(clutch.command(moved), dict.fromkeys(KEYS, 36.0))
        clutch.sent = dict.fromkeys(KEYS, 36.0)
        moved["wrist_roll.pos"] += 60
        self.assertEqual(clutch.command(moved)["wrist_roll.pos"], 38.0)
        # The downstream wrist guard accepted 36.3. No unserved travel is queued.
        clutch.sent["wrist_roll.pos"] = 36.3
        self.assertEqual(clutch.command(moved)["wrist_roll.pos"], 36.3)
        clutch.engage(dict.fromkeys(KEYS, 28.0))
        self.assertEqual(clutch.command(leader), dict.fromkeys(KEYS, 28.0))

    def test_native_phase_callbacks_record_actual_follower_command(self):
        from lerobot.rollout.strategies import dagger

        phase = dagger.DAggerPhase
        teleop = Mock()
        teleop.config.use_degrees = False
        teleop.calibration = calibration(1800)
        teleop.bus.read.return_value = 0
        robot = Mock()
        robot.inner.config.use_degrees = False
        robot.inner.config.max_relative_target = 20
        robot.inner.calibration = calibration(1800)
        hold = {k: 20.0 for k in JOINTS}
        robot.inner.bus.sync_read.return_value = hold
        targets = []

        def send(command):
            bounded = dict(command)
            bounded["wrist_roll.pos"] = min(20.2, bounded["wrist_roll.pos"])
            targets.append(bounded)
            return bounded

        robot.send_action.side_effect = send
        ctx = SimpleNamespace(
            hardware=SimpleNamespace(teleop=teleop, robot_wrapper=robot),
            processors=SimpleNamespace(teleop_action_processor=lambda item: item[0]),
        )
        engine, interpolator = Mock(), Mock()
        features = {"action": {"dtype": "float32", "shape": (6,), "names": list(KEYS)}}

        def loop(strategy, ctx):
            def transition(old, new):
                strategy._apply_transition(
                    old, new, engine, interpolator, ctx, dict.fromkeys(KEYS, 80.0)
                )

            transition(phase.AUTONOMOUS, phase.PAUSED)
            # DAgger may pass an upstream unclamped policy goal each paused tick.
            robot.send_action(dict.fromkeys(KEYS, 80.0))
            self.assertEqual(targets[-1], dict.fromkeys(KEYS, 20.0))
            transition(phase.PAUSED, phase.CORRECTING)
            start = dict.fromkeys(KEYS, 30.0)
            for position in (start, dict.fromkeys(KEYS, 31.0)):
                cmd = ctx.processors.teleop_action_processor((position, {}))
                robot.send_action(cmd)
                frame = dagger.build_dataset_frame(features, cmd, prefix=dagger.ACTION)
                actual = [targets[-1][k] for k in KEYS]
                for value, expected in zip(frame["action"], actual, strict=True):
                    self.assertAlmostEqual(float(value), expected, places=4)
            self.assertEqual(targets[1], dict.fromkeys(KEYS, 20.0))
            self.assertEqual(targets[-1]["gripper.pos"], 21.0)
            transition(phase.CORRECTING, phase.PAUSED)
            transition(phase.PAUSED, phase.AUTONOMOUS)

        with patch.object(dagger.DAggerStrategy, "_run_corrections_only", loop), passive_dagger():
            strategy = object.__new__(dagger.DAggerStrategy)
            strategy._run_corrections_only(ctx)
        teleop.disable_torque.assert_called_once()
        teleop.enable_torque.assert_not_called()
        teleop.send_feedback.assert_not_called()
        engine.pause.assert_called_once()
        engine.reset.assert_called_once()
        interpolator.reset.assert_called_once()
