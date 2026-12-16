import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from grip_attempt import GripAttempt, SingleGrasp


class GripAttemptTests(unittest.TestCase):
    def test_first_grip_allows_contact_and_release_then_blocks_reclosure(self):
        guard = SingleGrasp()
        for target in [21, 22, 29, 24, 20, 15, 12, 15, 13, 18, 23, 26, 25]:
            self.assertFalse(guard.would_regrasp(target))
        self.assertTrue(guard.would_regrasp(21))

    def replay(self, readings):
        grip = GripAttempt()
        grip.observe(10, 12, 12)  # Ignore startup alignment.
        grip.observe(16, 17, 26)
        for offset, measured in readings:
            grip.observe(16 + offset, 13, measured)
        grip.observe(16.51, 13, 6)
        return grip

    def test_only_samples_in_the_closure_window_determine_the_result(self):
        grip = self.replay([(0.2, 25), (0.26, 14), (0.32, 16), (0.43, 22)])
        self.assertEqual((grip.result, grip.opening), ("empty", 16))

    def test_threshold_is_strict_and_decision_latches(self):
        grip = self.replay([(0.26, 17), (0.33, 17), (0.44, 18)])
        grip.observe(20, 10, 10)
        self.assertEqual((grip.result, grip.opening), ("possible_contact", 17))

    def test_insufficient_observations_do_not_trigger_another_motion(self):
        grip = self.replay([(0.26, 14), (0.33, 13)])
        self.assertEqual(grip.result, "unconfirmed")
