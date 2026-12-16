"""Run lerobot-rollout with timers on every part of the control tick and a log of commanded versus
measured joint positions.

    python scripts/rollout_probe.py --strategy.type=base ... (same arguments as lerobot-rollout)

The block-to-bowl rollout uses this probe for every trial. At exit it prints mean and max per part, how many
times the network ran, and writes outputs/probe/<time>.csv with one row per send_action:
t_s, then goal and present position per joint (goal as the policy asked, before the step limit).
"""

from __future__ import annotations

import atexit
import csv
import runpy
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leader_paste  # noqa: E402
import lerobot_patches  # noqa: E402,F401  (applies on import)
from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: E402
from lerobot.robots.so_follower import so_follower  # noqa: E402
from lerobot.rollout.inference import sync as sync_engine  # noqa: E402

ARM_DIR = Path(__file__).resolve().parent.parent
TIMES: dict[str, list[float]] = {
    "get_observation": [],
    "get_action": [],
    "network": [],
    "send_action": [],
}
ROWS: list[list[float]] = []
T0 = time.perf_counter()
LAST_PRESENT: dict[str, float] = {}


def _timed(store: str, fn):
    def wrapper(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            TIMES[store].append((time.perf_counter() - t) * 1000)

    return wrapper


_orig_obs = so_follower.SOFollower.get_observation
_orig_send = so_follower.SOFollower.send_action


def _obs(self):
    t = time.perf_counter()
    obs = _orig_obs(self)
    TIMES["get_observation"].append((time.perf_counter() - t) * 1000)
    for k, v in obs.items():
        if k.endswith(".pos"):
            LAST_PRESENT[k] = float(v)
    return obs


def _send(self, action):
    t = time.perf_counter()
    sent = _orig_send(self, action)
    TIMES["send_action"].append((time.perf_counter() - t) * 1000)
    keys = sorted(k for k in action if k.endswith(".pos"))
    ROWS.append(
        [time.perf_counter() - T0]
        + [float(action[k]) for k in keys]
        + [LAST_PRESENT.get(k, float("nan")) for k in keys]
    )
    ROWS_KEYS[:] = keys
    return sent


ROWS_KEYS: list[str] = []


def _report() -> None:
    print("\n=== rollout probe")
    for name, xs in TIMES.items():
        if xs:
            print(
                f"  {name:<16} calls {len(xs):4d}   mean {np.mean(xs):6.1f} ms"
                f"   max {max(xs):6.1f} ms"
            )
    if ROWS:
        out = ARM_DIR / "outputs" / "probe"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{datetime.now():%Y-%m-%d_%H%M%S}.csv"
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                ["t_s"] + [f"goal {k}" for k in ROWS_KEYS] + [f"present {k}" for k in ROWS_KEYS]
            )
            w.writerows(ROWS)
        ticks = len(ROWS)
        span = ROWS[-1][0] - ROWS[0][0]
        print(f"  ticks {ticks} over {span:.1f} s = {ticks / span:.1f} Hz" if span > 0 else "")
        n = len(ROWS_KEYS)
        arr = np.array(ROWS)
        gap = np.abs(arr[:, 1 : 1 + n] - arr[:, 1 + n : 1 + 2 * n])
        gaps = zip(ROWS_KEYS, gap.mean(axis=0), strict=True)
        print(
            "  mean |goal - present| per joint: "
            + "  ".join(f"{k.removesuffix('.pos')}={g:.1f}" for k, g in gaps)
        )
        print(f"  wrote {path.relative_to(ARM_DIR)}")


def main() -> None:
    global _orig_obs
    # Same as run_lerobot.py: a policy folder with leader_library.npz turns the leader paste on.
    # The probe then wraps the pasted observation, so it measures the policy as it really runs.
    policy_dir = leader_paste.policy_dir_from_argv(sys.argv[1:])
    if policy_dir and leader_paste.enable(policy_dir):
        _orig_obs = so_follower.SOFollower.get_observation
    so_follower.SOFollower.get_observation = _obs
    so_follower.SOFollower.send_action = _send
    sync_engine.SyncInferenceEngine.get_action = _timed(
        "get_action", sync_engine.SyncInferenceEngine.get_action
    )
    ACTPolicy.predict_action_chunk = _timed("network", ACTPolicy.predict_action_chunk)
    atexit.register(_report)
    sys.argv = ["lerobot-rollout"] + sys.argv[1:]
    runpy.run_module("lerobot.scripts.lerobot_rollout", run_name="__main__")


if __name__ == "__main__":
    main()
