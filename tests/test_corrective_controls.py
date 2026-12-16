import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from lerobot.rollout.strategies import dagger

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import corrective_controls as ui


class CorrectiveControlsTests(unittest.TestCase):
    def setUp(self):
        self.controls = ui.CorrectiveControls()
        self.events = dagger.DAggerEvents()
        self.send = self.enterContext(patch.object(dagger, "send_next_action"))
        self.enterContext(self.controls.listen())

    def attach(self):
        self.assertIsNone(dagger._init_dagger_keyboard(self.events, None))

    def test_pause_stops_current_policy_tick_and_held_keys_do_not_advance(self):
        self.attach()
        dagger.send_next_action()
        self.send.assert_called_once()
        self.controls._key(ord(" "))
        self.assertIsNone(dagger.send_next_action())
        self.send.assert_called_once()
        self.assertEqual(self.events.consume_transition()[1].value, "paused")
        self.controls._key(ord(" "))
        self.assertIsNone(self.events.consume_transition())
        self.controls._key(9)
        self.assertEqual(self.events.consume_transition()[1].value, "correcting")
        self.controls._key(9)
        self.assertIsNone(self.events.consume_transition())
        self.controls._key(ord("c"))
        self.assertEqual(self.events.consume_transition()[1].value, "paused")
        for key in [ord("c"), ord(" "), 9]:
            self.controls._key(key)
            self.assertIsNone(self.events.consume_transition())

    def test_approach_limit_prevents_next_policy_action(self):
        with patch.object(ui.time, "monotonic", return_value=20):
            self.attach()
        with patch.object(ui.time, "monotonic", return_value=52):
            self.assertIsNone(dagger.send_next_action())
        self.send.assert_not_called()
        self.assertEqual(self.events.consume_transition()[1].value, "paused")

    def test_grasp_pause_ignores_home_motion_and_blocks_next_action_on_closure(self):
        self.attach()

        def sample(shoulder, gripper):
            self.controls.observe_grasp({"shoulder_lift.pos": shoulder, "gripper.pos": gripper})

        sample(-98, 35)
        sample(12, 23)
        sample(36, 30)
        sample(36, 29.5)
        self.assertIsNone(self.events.consume_transition())
        sample(36, 28)
        self.assertIsNone(dagger.send_next_action())
        self.send.assert_not_called()
        self.assertEqual(self.events.consume_transition()[1].value, "paused")
        sample(36, 27)
        self.assertIsNone(self.events.consume_transition())

    def test_early_close_latches_stop_through_dagger_reset(self):
        self.controls._key(27)
        self.attach()
        self.events.reset()
        self.assertTrue(self.events.stop_recording.is_set())
        self.assertIsNone(dagger.send_next_action())
        self.send.assert_not_called()

    def test_closed_window_interrupts_before_next_action_and_does_not_reopen(self):
        self.attach()
        frame = np.zeros((360, 960, 3), dtype=np.uint8)
        with (
            patch.object(ui.cv2, "imshow") as show,
            patch.object(ui.cv2, "setMouseCallback"),
            patch.object(ui.cv2, "getWindowProperty", side_effect=[1, 0]),
            patch.object(ui.cv2, "waitKey", return_value=-1),
        ):
            self.controls.display(frame, "trial")
            with self.assertRaises(KeyboardInterrupt):
                self.controls.display(frame, "trial")
            self.controls.display(frame, "trial")
        self.assertTrue(self.events.stop_recording.is_set())
        show.assert_called_once()
        self.assertEqual(show.call_args.args[1].shape[0], frame.shape[0] + 86)
        self.assertFalse(frame.any())

    def draw(self):
        frame = np.zeros((360, 960, 3), dtype=np.uint8)
        with (
            patch.object(ui.cv2, "imshow"),
            patch.object(ui.cv2, "setMouseCallback") as register,
            patch.object(ui.cv2, "getWindowProperty", return_value=1),
            patch.object(ui.cv2, "waitKey", return_value=-1),
        ):
            self.controls.display(frame, "trial")
        return register

    def mouse(self, event, action):
        x0, y0, x1, y1 = self.controls.buttons[action]
        self.controls._mouse(event, (x0 + x1) // 2, (y0 + y1) // 2, 0, None)

    def click(self, action):
        self.mouse(ui.cv2.EVENT_LBUTTONDOWN, action)
        self.mouse(ui.cv2.EVENT_LBUTTONUP, action)

    def test_clicks_and_t_follow_each_single_take_phase(self):
        self.draw().assert_called_once()
        self.click("pause")
        self.assertIsNone(self.events.consume_transition())
        self.attach()
        with self.assertLogs(ui.log, level="INFO") as log:
            self.controls._key(ord("t"))
            self.click("pause")
        self.assertIn("ignored takeover from T during autonomous", log.output[0])
        self.assertEqual(self.events.consume_transition()[1].value, "paused")
        with self.assertLogs(ui.log, level="INFO") as log:
            self.draw().assert_not_called()
            self.click("takeover")
        self.assertIn("preview phase paused", log.output[0])
        self.assertIn("takeover requested by preview click", log.output[1])
        self.assertEqual(self.events.consume_transition()[1].value, "correcting")
        self.click("takeover")
        self.assertIsNone(self.events.consume_transition())
        self.click("save")
        self.assertEqual(self.events.consume_transition()[1].value, "paused")
        self.click("takeover")
        self.assertIsNone(self.events.consume_transition())

    def test_drag_background_and_phase_change_while_pressed_do_not_engage(self):
        self.attach()
        self.draw()
        self.mouse(ui.cv2.EVENT_LBUTTONDOWN, "takeover")  # disabled at press
        self.controls._key(ord(" "))
        self.events.consume_transition()
        self.mouse(ui.cv2.EVENT_LBUTTONUP, "takeover")
        self.assertIsNone(self.events.consume_transition())
        self.mouse(ui.cv2.EVENT_LBUTTONDOWN, "takeover")
        self.controls._mouse(ui.cv2.EVENT_MOUSEMOVE, 20, 20, 0, None)
        self.mouse(ui.cv2.EVENT_LBUTTONUP, "takeover")
        self.assertIsNone(self.events.consume_transition())
        self.controls._mouse(ui.cv2.EVENT_LBUTTONDOWN, 20, 20, 0, None)
        self.mouse(ui.cv2.EVENT_LBUTTONUP, "takeover")
        self.assertIsNone(self.events.consume_transition())
        self.controls._key(ord("T"))
        self.assertEqual(self.events.consume_transition()[1].value, "correcting")
