"""Leader paste: show the policy a recorded picture of the operator's hand on the leader arm.

Why: in the v3 demos the side camera ('wrist' key) sees the leader arm and the operator’s hand in its left
half (x < 640). ACT learned to read that leader as its cue. On a policy run the leader sits parked
with no hand, so the policy waits, swings without opening the gripper and turns back home. Offline
on held-out demos, pasting a recorded left half whose follower state is nearest the live follower
state gave the same plans as the real frames (grasp closed 20 of 20 a second before the grasp, no
turn-backs), and the parked left half turned 95 to 100 percent of mid-reach plans back home.

What it does: wraps SOFollower.get_observation. After each read, the left half of the side camera
image is replaced with the library frame whose 6-joint follower state is nearest the live state.
The right half (the follower, the block, the bowl) stays live. The scene camera is untouched.

When it is on: only when the policy folder holds leader_library.npz
(scripts/build_leader_library.py). scripts/run_lerobot.py checks --policy.path and calls enable().
Any other policy runs unchanged."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

CAM_KEY = "wrist"  # the side camera's key in config/cameras.yaml
CROP_X = 640  # left half of the 1280-wide side image: leader arm and operator
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
LIBRARY_NAME = "leader_library.npz"


class LeaderLibrary:
    def __init__(self, path: Path) -> None:
        d = np.load(path, allow_pickle=False)
        self.states = d["states"].astype(np.float32)
        self.offsets = d["offsets"]
        self.blob = d["blob"]
        self.crop_x = int(d["crop_x"])
        self._last_index = -1
        self._last_image: np.ndarray | None = None
        self.uses: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.states)

    def nearest(self, state: np.ndarray) -> int:
        return int(np.argmin(np.linalg.norm(self.states - state, axis=1)))

    def image(self, i: int) -> np.ndarray:
        if i != self._last_index:
            jpg = self.blob[self.offsets[i] : self.offsets[i + 1]]
            self._last_image = cv2.imdecode(jpg, cv2.IMREAD_UNCHANGED)
            self._last_index = i
        assert self._last_image is not None
        return self._last_image

    def paste(self, frame: np.ndarray, state: np.ndarray) -> np.ndarray:
        """A copy of the side frame, its left half replaced by the nearest library frame."""
        i = self.nearest(state)
        left = self.image(i)
        if frame.ndim != 3 or frame.shape[0] != left.shape[0] or frame.shape[1] < self.crop_x:
            return frame  # unexpected size: leave the frame alone rather than feed a broken picture
        out = frame.copy()
        out[:, : self.crop_x] = left
        self.uses[i] = self.uses.get(i, 0) + 1
        return out


_library: LeaderLibrary | None = None


def enable(policy_dir: str | Path) -> bool:
    """Turn the paste on if the policy folder holds a library. Returns True when on."""
    global _library
    path = Path(policy_dir) / LIBRARY_NAME
    if not path.is_file():
        return False
    from lerobot.robots.so_follower import so_follower

    t0 = time.perf_counter()
    _library = LeaderLibrary(path)
    original = so_follower.SOFollower.get_observation

    def get_observation_with_paste(self):  # type: ignore[no-untyped-def]
        obs = original(self)
        frame = obs.get(CAM_KEY)
        if frame is not None and _library is not None:
            state = np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=np.float32)
            obs[CAM_KEY] = _library.paste(frame, state)
        return obs

    so_follower.SOFollower.get_observation = get_observation_with_paste
    print(
        f"[leader paste] ON: {len(_library)} recorded frames from {path} "
        f"({(time.perf_counter() - t0) * 1e3:.0f} ms to load)",
        flush=True,
    )
    return True


def policy_dir_from_argv(argv: list[str]) -> str | None:
    for a in argv:
        if a.startswith("--policy.path="):
            return a.split("=", 1)[1]
    return None
