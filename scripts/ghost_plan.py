"""Offline ACT chunk prediction using LeRobot observation and processor conventions."""

from __future__ import annotations

from pathlib import Path

import numpy as np

ARM_DIR = Path(__file__).resolve().parent.parent
TASK = "Pick up the block and put it in the bowl"


def policy_dir(name: str) -> Path:
    p = ARM_DIR / "policies" / name
    return p if p.is_dir() else Path(name)


def pick_device(want: str | None = None) -> str:
    import torch

    if want:
        return want
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Planner:
    """Loads a policy folder once. plan() returns the predicted N x 6 chunk in dataset units."""

    def __init__(self, policy: str, device: str | None = None, paste: bool = False):
        import torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        self.torch = torch
        self.device = pick_device(device)
        path = policy_dir(policy)
        self.name = path.name
        self.policy = ACTPolicy.from_pretrained(str(path)).to(self.device).eval()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config,
            pretrained_path=str(path),
            preprocessor_overrides={"device_processor": {"device": self.device}},
            postprocessor_overrides={"device_processor": {"device": self.device}},
        )
        self.library = None
        self.last_images: dict[str, np.ndarray] = {}
        if paste:
            from leader_paste import LIBRARY_NAME, LeaderLibrary

            lib = path / LIBRARY_NAME
            if not lib.is_file():
                raise SystemExit(f"--paste asked for, but {lib} does not exist")
            self.library = LeaderLibrary(lib)

    def plan(
        self, state: np.ndarray, images: dict[str, np.ndarray], task: str = TASK
    ) -> np.ndarray:
        """state: 6 joints, dataset units. images: key -> H x W x 3 uint8 RGB, as cameras give."""
        from lerobot.policies.utils import prepare_observation_for_inference

        imgs = dict(images)
        if self.library is not None and "wrist" in imgs:
            imgs["wrist"] = self.library.paste(imgs["wrist"], state.astype(np.float32))
        self.last_images = imgs
        obs = {"observation.state": state.astype(np.float32)}
        for key, frame in imgs.items():
            obs[f"observation.images.{key}"] = np.ascontiguousarray(frame)
        obs = prepare_observation_for_inference(
            obs, self.torch.device(self.device), task, "so101_follower"
        )
        obs = self.pre(obs)
        with self.torch.inference_mode():
            chunk = self.policy.predict_action_chunk(obs)
        chunk = self.post(chunk)
        return chunk.squeeze(0).float().cpu().numpy()
