"""Offline phase interlocks for the camera-guided block-to-bowl rollout."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import block_to_bowl_guidance as guide  # noqa: E402


class OverheadTests(unittest.TestCase):
    def test_bowl_center_with_thin_connected_patch_of_mat(self):
        image = np.zeros((360, 480, 3), dtype=np.uint8)
        cv2.circle(image, (252, 240), 50, (40, 200, 30), -1)
        cv2.line(image, (300, 240), (360, 250), (40, 200, 30), 3)
        _, bowl, _ = guide.overhead(image)
        np.testing.assert_allclose(bowl, (252, 240, 50), atol=2)


class Cell01StagedTests(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([0.18, 0.010, 0.039])
        self.pose = np.eye(4)
        self.pose[2, 2] = -1
        self.pose[:3, 3] = self.xyz
        self.model = Mock()
        self.model.link_poses.return_value = {guide.TCP_LINK: self.pose}
        self.model.tcp.side_effect = lambda q: self.pose[:3, 3].copy()
        self.g = guide.BowlGuidance(self.model, cell01_staged=True)
        self.g.radial_pitch = Mock(return_value=np.deg2rad(7.3))
        self.block = guide.Wrist(
            np.array([169.0, 115.0]),
            np.array([70.0, 70.0]),
            0.0,
            True,
            np.array([[140.0, 70.0], [140.0, 160.0]]),
        )
        self.g.hover_view = Mock(return_value=(self.block, False))
        self.g.contact_view = Mock(return_value=(None, False))
        self.pixel = np.array([160.0, 127.0])
        self.bowl = np.array([251.0, 243.0, 55.0])
        self.g.scene_measure = Mock(return_value=(self.pixel, self.bowl, None))
        self.g.cell_level_step = Mock(side_effect=lambda *args: self.g.stage_command.copy())
        self.q = np.array([0.0, -65.0, 65.0, 69.0, -57.0, 32.0])
        self.policy = self.q + np.array([5.0, 5.0, -4.0, 0.0, 0.0, -25.0])
        self.t = 0.0

    def step(self, stamps=None, elapsed=0.05):
        self.t += elapsed
        return self.g.step(
            self.q,
            self.policy,
            "top RGB",
            "raw wrist RGB",
            (self.t, self.t) if stamps is None else stamps,
            self.t,
        )

    def test_locate_then_rise_then_level_transit_then_fresh_wrist_handoff(self):
        self.g.scene_measure.return_value = (None, self.bowl, None)
        for _ in range(4):
            np.testing.assert_equal(self.step(), self.q)
        self.g.scene_measure.return_value = (self.pixel, self.bowl, None)
        for _ in range(3):
            self.step()
        self.assertEqual(self.g.phase, "approach")
        self.assertGreater(self.step()[5], 30)
        self.g.hover_view.assert_not_called()
        self.pose[2, 3] = 0.055
        self.step()
        for _ in range(10):
            self.step()
        self.assertEqual(self.g.phase, "overhead hover")
        self.g.hover_view.assert_not_called()
        _, _, delta = self.g.cell_level_step.call_args.args
        self.assertLessEqual(np.linalg.norm(delta), 0.001801)
        self.assertGreater(delta @ (self.g.target_xy - self.pose[:2, 3]), 0)
        self.pose[:2, 3] = self.g.target_xy
        for _ in range(3):
            self.step()
        self.assertEqual(self.g.phase, "wrist centering")
        self.g.hover_view.assert_called_with("raw wrist RGB")
        self.block.center = self.block.target(0.055)
        for _ in range(6):
            self.step()
        for _ in range(3):
            self.step(stamps=(self.t - 0.1, self.t - 0.1))
        self.assertEqual(self.g.phase, "wrist centering")
        self.block.center += [25.0, 0.0]
        self.step()
        for _ in range(7):
            self.step()
        self.assertEqual(self.g.phase, "wrist centering")
        self.assertEqual(self.g.count, 0)
        self.block.center = self.block.target(0.055)
        for _ in range(12):
            self.step()
            if self.g.phase == "descend":
                break
        self.assertEqual(self.g.phase, "descend")

    def test_cannot_advance_descent_with_repeated_or_lost_wrist(self):
        self.g.enter("descend")
        self.g.height = 0.039
        self.block.center = self.block.target(self.g.height)
        self.g.move_tip = Mock(return_value=self.q.copy())
        self.step()
        self.step(stamps=(self.t, self.t))
        self.assertEqual(self.g.move_tip.call_count, 1)
        cmd = self.step(stamps=(self.t - 0.4, self.t - 0.4))
        self.assertEqual(self.g.phase, "retract")
        self.assertGreaterEqual(cmd[5], self.q[5])
        self.pose[2, 3] = guide.HOVER
        self.step()
        self.assertEqual(self.g.phase, "empty grasp")

    def test_hover_view_cannot_authorize_contact_and_lost_grasp_retracts_open(self):
        self.g.enter("descend")
        self.pose[2, 3] = 0.0
        self.block.center = self.block.target(0.0)
        self.g.move_tip = Mock(return_value=self.q.copy())
        self.step()
        self.assertEqual(self.g.phase, "retract")
        self.g.move_tip.assert_not_called()
        self.g.enter("grasp")
        self.g.release_pose = self.q.copy()
        self.g.close_target = 13.0
        self.q[5] = 18.0
        self.assertGreater(self.step()[5], self.q[5])
        self.assertEqual(self.g.phase, "retract")

    def test_overhead_continues_past_twelve_seconds_then_stops_on_stall(self):
        for _ in range(3):
            self.step()
        self.pose[2, 3] = 0.055
        for _ in range(12):
            self.step()
        self.assertEqual(self.g.phase, "overhead hover")
        for _ in range(135):
            error = self.g.target_xy - self.pose[:2, 3]
            self.pose[:2, 3] += 0.0004 * error / np.linalg.norm(error)
            self.step(elapsed=0.1)
        self.assertEqual(self.g.phase, "overhead hover")
        for _ in range(32):
            self.step(elapsed=0.1)
        self.assertEqual(self.g.phase, "hover stopped")

    def test_stalled_rise_times_out_without_wrist_handoff(self):
        self.g.enter("approach")
        self.step()
        self.step(elapsed=6.1)
        self.assertEqual(self.g.phase, "hover stopped")
        self.g.hover_view.assert_not_called()

    def test_wrist_progress_extends_alignment_until_half_second_centered(self):
        self.g.enter("wrist centering")
        self.g.stage_command = self.q.copy()
        self.g.settled_z = self.xyz[2]
        self.g.hover_origin = self.xyz.copy()
        self.g.wrist_origin = self.xyz[:2].copy()
        center = self.block.target(self.xyz[2])
        for x_error in np.linspace(34.0, 11.0, 100):
            self.block.center = center + [x_error, 0.0]
            self.step(elapsed=0.1)
            if self.g.phase == "descend":
                break
        self.assertGreater(self.t, 7.0)
        self.assertEqual(self.g.phase, "descend")


class GuidanceTests(unittest.TestCase):
    def setUp(self):
        model = Mock()
        self.pose = np.eye(4)
        self.pose[2, 3] = guide.HOVER
        model.link_poses.return_value = {guide.TCP_LINK: self.pose}
        model.tcp.return_value = self.pose[:3, 3]
        self.g = guide.BowlGuidance(model)
        self.g.target_xy = np.zeros(2)
        self.g.move_tip = lambda q, delta, roll_deg=0: q.copy()
        self.q = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 30.0])
        self.bowl = np.array([252.0, 240.0, 50.0])
        self.g.bowl = self.bowl
        self.g.pickup_pixel = self.bowl[:2].copy()
        self.scene = self.enterContext(patch.object(guide, "overhead"))
        self.scene.return_value = (None, self.bowl, self.bowl[:2])
        self.camera = self.enterContext(patch.object(guide, "wrist_view"))
        self.block = guide.Wrist(
            np.array([169.0, 115.0]),
            np.array([70.0, 70.0]),
            0.0,
            True,
            np.array([[140.0, 70.0], [140.0, 160.0]]),
        )
        self.camera.return_value = (self.block, False)
        self.tick = 0

    def step(self, stamps=None):
        self.tick += 1
        now = self.tick / 24
        return self.g.step(self.q, self.q, None, None, stamps or (now, now), now)

    def test_three_distinct_aligned_frames_then_retract_on_loss(self):
        self.g.enter("align")
        self.step()
        self.step((1 / 24, 1 / 24))
        self.step()
        self.assertEqual(self.g.phase, "align")
        self.step()
        self.assertEqual(self.g.phase, "descend")
        self.block.full = False
        np.testing.assert_equal(self.step(), self.q)
        self.assertEqual(self.g.phase, "retract")

    def test_hover_holds_fixed_target_until_height_settles(self):
        self.g.hover_only = True
        self.g.enter("align")
        for tick in range(20):
            self.pose[2, 3] = guide.HOVER + 0.002 * (tick % 2)
            np.testing.assert_equal(self.step(), self.q)
            self.assertEqual(self.g.phase, "height settle")
        for _ in range(18):
            self.step()
            if self.g.phase == "overhead hover":
                break
        self.assertEqual(self.g.phase, "overhead hover")

    def test_first_lateral_step_preserves_loaded_height_target(self):
        self.g.hover_only = True
        self.g.phase = "overhead hover"
        self.g.hover_pose = self.q.copy()
        self.g.hover_z = guide.HOVER
        self.g.commanded_hover_z = guide.HOVER + 0.0075
        self.g.model.tcp.side_effect = lambda q: np.array(
            [0.0, 0.0, guide.HOVER if q is self.q else self.g.commanded_hover_z]
        )
        self.g.hover_origin = self.pose[:3, 3].copy()
        self.g.since = self.g.last_adjust = 0.0
        self.g.target_xy = np.array([0.015, 0.0])
        self.camera.return_value = (None, False)
        self.g.move_tip = Mock(return_value=self.q.copy())
        self.tick = 8
        self.step()
        delta = self.g.move_tip.call_args.args[1]
        self.assertGreater(delta[0], 0.0)
        self.assertAlmostEqual(delta[2], 0.0)

    def test_no_descent_for_rotated_block(self):
        self.g.enter("align")
        self.block.angle = 30.0
        for _ in range(8):
            self.step()
        self.assertEqual(self.g.phase, "align")

    def test_wrist_handoff_with_partial_block_and_distant_overhead_estimate(self):
        self.g.enter("approach")
        self.g.target_xy = np.array([0.30, -0.20])
        self.block.full = False
        self.block.center += [30.0, 0.0]
        self.pose[:3, :3] = np.eye(3)
        self.g.move_tip = Mock(return_value=self.q.copy())
        for _ in range(4):
            self.step()
        self.assertTrue(self.g.wrist_acquired)
        self.assertEqual(self.g.phase, "align")
        self.scene.assert_not_called()
        delta = self.g.move_tip.call_args.args[1]
        self.assertGreater(np.linalg.norm(delta[:2]), 0.0)
        self.assertLessEqual(np.linalg.norm(delta[:2]), 0.001001)
        self.assertEqual(self.g.move_tip.call_args.args[2], 0.0)
        self.camera.return_value = (None, False)
        self.g.move_tip.reset_mock()
        np.testing.assert_equal(self.step(), self.q)
        self.g.move_tip.assert_not_called()
        self.scene.assert_not_called()

    def test_wrist_centering_finishes_at_open_hover(self):
        self.g.hover_only = self.g.align_hover = True
        self.g.enter("align")
        for _ in range(80):
            cmd = self.step()
            self.assertEqual(cmd[5], self.q[5])
            self.assertNotIn(self.g.phase, ("descend", "grasp"))
            if self.g.phase == "hover complete":
                break
        self.assertEqual(self.g.phase, "hover complete")

    def test_overhead_tracks_gripper_until_partial_wrist_handoff(self):
        self.g.hover_only = self.g.align_hover = True
        self.g.enter("align")
        self.scene.return_value = (None, self.bowl, self.g.pickup_pixel + [70.0, 0.0])
        self.g.move_tip = Mock(return_value=self.q.copy())
        for _ in range(30):
            self.step()
        self.assertEqual(self.g.phase, "overhead hover")
        delta = self.g.move_tip.call_args.args[1]
        expected = guide.limited(guide.TABLE_XY @ [-70.0, 0.0], 0.001)
        np.testing.assert_allclose(delta, [*expected, 0.0])
        self.block.full = False
        self.scene.return_value = (None, self.bowl, self.g.pickup_pixel + [30.0, 0.0])
        for _ in range(24):
            self.step()
        self.assertEqual(self.g.phase, "wrist centering")
        self.block.full = True
        for _ in range(15):
            self.step()
            if self.g.phase == "hover complete":
                break
        self.assertEqual(self.g.phase, "hover complete")

    def test_wrist_centering_stops_on_height_loss(self):
        self.g.hover_only = self.g.align_hover = True
        self.g.enter("align")
        self.block.angle = 30.0
        for _ in range(40):
            self.step()
            if self.g.phase == "wrist centering":
                break
        self.assertEqual(self.g.phase, "wrist centering")
        self.pose[2, 3] -= 0.0015
        self.step()
        self.assertEqual(self.g.phase, "hover stopped")

    def test_height_feedback_precedes_more_wrist_motion(self):
        self.g.align_hover = True
        self.g.settled_z = guide.HOVER
        self.g.hover_pose = self.q.copy()
        self.g.commanded_hover_z = guide.HOVER
        self.g.move_tip = Mock(return_value=self.q.copy())
        self.g.level_hover_step(np.array([0.001, 0.0]), guide.HOVER - 0.0007, 1.0)
        _, delta, roll = self.g.move_tip.call_args.args
        np.testing.assert_allclose(delta, [0.0, 0.0, 0.0005])
        self.assertEqual(roll, 0.0)

    def test_guided_pickup_waits_for_verified_hover(self):
        self.g.align_hover = True
        self.g.enter("align")
        self.block.angle = 28.0
        for _ in range(40):
            self.step()
        self.assertEqual(self.g.phase, "wrist centering")
        self.block.angle = 0.0
        for _ in range(10):
            self.step()
            self.assertEqual(self.g.phase, "wrist centering")
        for _ in range(8):
            self.step()
            if self.g.phase == "descend":
                break
        self.assertEqual(self.g.phase, "descend")

    def test_empty_close_relocates_the_shifted_block_once(self):
        self.g.enter("grasp")
        self.g.release_pose = self.q.copy()
        self.g.close_target = 11.5
        self.q[5] = 12.0
        np.testing.assert_equal(self.step(), self.q)
        self.assertEqual(self.g.phase, "retract")
        self.step()
        self.assertEqual(self.g.phase, "reacquire")
        self.q[5] = 30.0
        shifted = np.array([155.0, 152.0])
        self.scene.return_value = (shifted, self.bowl, None)
        self.step()
        self.step()
        self.assertEqual(self.g.phase, "reacquire")
        self.step()
        self.assertEqual(self.g.phase, "align")
        np.testing.assert_equal(self.g.pickup_pixel, shifted)
        np.testing.assert_allclose(self.g.target_xy, guide.TABLE_XY @ shifted + guide.TABLE_ORIGIN)
        self.g.enter("grasp")
        self.q[5] = 12.0
        self.step()
        self.assertEqual(self.g.phase, "retract")
        self.step()
        self.assertEqual(self.g.phase, "empty grasp")

    def test_pressure_without_block_between_pads_cannot_start_lift(self):
        self.g.enter("grasp")
        self.g.release_pose = self.q.copy()
        self.g.close_target = 11.0
        self.q[5] = 18.7
        self.block.full = False
        for _ in range(20):
            self.step()
        self.assertEqual(self.g.phase, "grasp")
        self.block.full = True
        self.step()
        self.step()
        self.assertEqual(self.g.phase, "grasp")
        self.step()
        self.assertEqual(self.g.phase, "lift")

    def test_one_sided_grasp_at_contact_height_retracts_without_lowering(self):
        self.g.enter("descend")
        self.pose[2, 3] = guide.GRASP_HEIGHT
        self.block.center = self.block.target(guide.GRASP_HEIGHT)
        # The apparent center is aligned but the fingertips miss one side.
        self.block.tips[:, 1] = self.block.center[1] + np.array([-10.0, 10.0])
        self.g.move_tip = Mock(side_effect=AssertionError("cannot descend further"))
        np.testing.assert_equal(self.step(), self.q)
        self.assertEqual(self.g.phase, "retract")

    def test_contact_needs_half_second(self):
        self.g.enter("grasp")
        self.g.release_pose = self.q.copy()
        self.g.close_target = 11.0
        self.q[5] = 18.7
        for _ in range(12):
            self.step()
        self.assertEqual(self.g.phase, "grasp")
        self.step()
        self.step()
        self.assertEqual(self.g.phase, "lift")

    def test_unverified_pressure_times_out_at_pickup(self):
        self.g.enter("grasp")
        self.g.release_pose = self.q.copy()
        self.g.close_target = 11.0
        self.q[5] = 18.7
        self.camera.return_value = (None, False)
        for _ in range(75):
            self.step()
            if self.g.phase != "grasp":
                break
        self.assertEqual(self.g.phase, "retract")

    def test_lateral_carry_requires_visible_block_after_lifting(self):
        self.g.enter("lift")
        self.g.lift_xy = np.zeros(2)
        self.g.close_target = 11.0
        self.q[5] = 18.7
        self.pose[2, 3] = guide.CARRY_HEIGHT
        self.camera.return_value = (None, False)
        for _ in range(6):
            self.step()
        self.assertEqual(self.g.phase, "lift")
        self.camera.return_value = (self.block, False)
        for _ in range(3):
            self.step()
        self.assertEqual(self.g.phase, "carry")

    def test_carry_needs_both_views_before_opening(self):
        self.g.enter("carry")
        self.q[5] = 18.7
        self.g.close_target = 11.0
        for _ in range(4):
            self.assertEqual(self.step()[5], 11.0)
        self.camera.return_value = (None, True)
        self.scene.return_value = (None, None, None)
        for _ in range(4):
            self.assertEqual(self.step()[5], 11.0)
        self.scene.return_value = (None, self.bowl, self.bowl[:2])
        for _ in range(3):
            self.step()
        self.assertEqual(self.g.phase, "release")
        self.assertGreater(self.step()[5], self.q[5])

    def test_stale_observation_cannot_authorize_grasp(self):
        self.g.enter("descend")
        self.pose[2, 3] = -0.025
        self.block.center = self.block.target(-0.025)
        self.step()
        self.step()
        self.step((-1.0, -1.0))
        self.assertEqual(self.g.count, 0)
        self.step()
        self.assertEqual(self.g.phase, "descend")


if __name__ == "__main__":
    unittest.main()
