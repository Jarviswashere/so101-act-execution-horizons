"""No USB, cameras, network access, or downloaded policy required."""

import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import matched_trial_screen as screen
import trials as t
from local_trial_video import policy_scene
from replay import score


class Protocol(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.parent = self.root / "original"
        self.parent.mkdir()
        self.cfg = json.loads((t.ROOT / "config/policy.example.json").read_text())
        t.save(self.parent / "config.json", self.cfg)
        for name in ("model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
            (self.parent / name).write_bytes(b"fixture")
        self.session = self.root / "session"
        self.schedule = dict(
            placement="free", execute=80, label="ACT-exec80", hashes={"model": "fixed"}
        )

    def test_same_weights_one_config_change(self):
        for n in t.STEPS:
            dest = self.root / str(n)
            t.policy_view(self.parent, dest, n)
            self.assertTrue(
                (dest / "model.safetensors").samefile(self.parent / "model.safetensors")
            )
            self.assertEqual(
                json.loads((dest / "config.json").read_text()), dict(self.cfg, n_action_steps=n)
            )
        self.assertEqual(json.loads((self.parent / "config.json").read_text()), self.cfg)

    def test_wrong_parent(self):
        for change in [
            dict(chunk_size=100),
            dict(temporal_ensemble_coeff=0.01),
            dict(n_action_steps=92),
            dict(input_features={}),
        ]:
            t.save(self.parent / "config.json", {**self.cfg, **change})
            with self.assertRaises(ValueError):
                t.policy_view(self.parent, self.root / "bad", 80)

    def test_incomplete_checkpoint(self):
        (self.parent / "model.safetensors").unlink()
        with self.assertRaises(FileNotFoundError):
            t.policy_view(self.parent, self.root / "bad", 92)

    def test_live_screen_simulated(self):
        # Exercise all twenty slots and the score-later path without devices.
        t.prepare(self.session, self.schedule, False)
        (self.root / ".state").mkdir()

        def fake(folder, label, **kw):
            d = folder / label
            d.mkdir()
            (d / "overhead-start.jpg").touch()
            return np.zeros((360, 480, 3), dtype=np.uint8)

        with (
            patch.object(screen, "ARM", self.root),
            patch.object(screen, "live_cameras", return_value=nullcontext((self.root, {}, {}))),
            patch.object(screen, "display", return_value=32),
            patch.object(screen, "verify_evidence") as verify,
            patch.object(screen.cv2, "namedWindow"),
            patch.object(screen.cv2, "resizeWindow"),
            patch.object(screen.cv2, "destroyAllWindows"),
        ):
            screen.run_session(
                self.session,
                20,
                ["ACT-exec80"],
                {"ACT-exec80": self.parent},
                [],
                False,
                fake,
                reference_positions=t.CELLS,
                score_later=True,
            )
        self.assertEqual(verify.call_count, 20)
        self.assertEqual(len(t.reference_files(self.session, self.schedule["hashes"])), 20)
        for p in self.session.glob("cell-*/*/score.json"):
            self.assertEqual(json.loads(p.read_text()), {"status": "unscored"})
        with self.assertRaises(ValueError):
            t.reference_files(self.session, {"model": "changed"})
        with self.assertRaises(ValueError):
            t.prepare(self.session, self.schedule, True)

    def test_resume_preserves_interruption(self):
        t.prepare(self.session, self.schedule, False)
        label = self.schedule["label"]
        done = []
        for i in (1, 2):
            p = self.session / f"cell-{i:02d}" / label
            p.mkdir(parents=True)
            t.save(p / "score.json", dict(status="unscored"))
            done.append(dict(cell=i, checkpoint=label))
        t.save(self.session / "completed.json", done)
        p = self.session / "cell-03" / label
        p.mkdir(parents=True)
        with self.assertRaises(ValueError):
            t.prepare(self.session, self.schedule, True)
        (p / "rollout.log").write_text("SOFollower disconnected")
        self.assertEqual(t.prepare(self.session, self.schedule, True), done)
        self.assertEqual(len(list(self.session.glob("interrupted-*/*/rollout.log"))), 1)
        with self.assertRaises(ValueError):
            t.prepare(self.session, dict(self.schedule, execute=92), True)

    def test_reference_guard(self):
        t.prepare(self.session, self.schedule, False)
        with self.assertRaises(ValueError):
            t.reference_files(self.session, self.schedule["hashes"])
        t.save(self.session / "completed.json", [dict(cell=2, checkpoint=self.schedule["label"])])
        with self.assertRaises(ValueError):
            t.resume_state(self.session, self.schedule)

    def test_scene(self):
        rgb = np.zeros((1080, 1920, 3), np.uint8)
        rgb[:, 240:1680] = 99
        self.assertTrue(np.all(policy_scene(rgb) == 99))
        with self.assertRaises(ValueError):
            policy_scene(rgb[:100])

    def test_grasp_requires_three_samples(self):
        class Model:
            def tcp(self, a):
                return a[:3]

        a = np.zeros((200, 6))
        a[:, -1] = 24
        a[78:80, -1] = 10
        self.assertEqual(score(a, a, 0, 78, Model())["passed"], 0)
        a[80, -1] = 10
        result = score(a, a, 0, 78, Model())
        self.assertEqual((result["passed"], result["close_index"]), (1, 78))
        self.assertEqual(score(a, a, 0, 59, Model())["passed"], 0)
        self.assertEqual(score(a, a, 0, 60, Model())["passed"], 1)


class WristProfile(unittest.TestCase):
    def test_missing_profile_refused(self):
        from rig import envelope

        with patch.dict("os.environ", {}, clear=True), self.assertRaises(ValueError):
            envelope("test")

    def test_unit_specific_bounds(self):
        from rig import envelope

        env = dict(
            WRIST_FOLLOWER_ID="test",
            WRIST_MOTOR_ID="5",
            WRIST_MIN_TICKS="500",
            WRIST_MAX_TICKS="1000",
            WRIST_HOMING_OFFSET="0",
        )
        with patch.dict("os.environ", env):
            self.assertEqual(envelope("test"), (5, 0, 500, 1000))
            with self.assertRaises(ValueError):
                envelope("different")
        for change in [
            dict(WRIST_MAX_TICKS="500"),
            dict(WRIST_FOLLOWER_ID="follower_a"),
            dict(WRIST_MOTOR_ID="4"),
        ]:
            with patch.dict("os.environ", {**env, **change}), self.assertRaises(ValueError):
                envelope(change.get("WRIST_FOLLOWER_ID", "test"))
