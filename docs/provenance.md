# From the workbench to this repository

The starting project is [jarvis-arm at 8c906de](https://github.com/Jarviswashere/jarvis-arm/tree/8c906de9b87589682a6c321c8f31212ad656e7e4). That public revision contains the earlier SO-101 tooling. The experiment used additional local scripts. This repository is a curated snapshot of those scripts, with one launcher for the three conditions. It has independent history.

| Original project file | Review copy | Change |
| --- | --- | --- |
| run_64k_local20.py, run_64k_80_free20.py, run_64k_92_free20.py, run_64k_100_match80.py | [trials.py](../scripts/trials.py) | Supply the checkpoint and 80-step reference session explicitly. Build a temporary policy view, pin the originals by hash and check the queue at all three lengths. |
| resume_144124_trial3.py | [prepare and resume_state](../scripts/trials.py) | Generalize the original third-slot recovery. Validate completion order and schedule. Preserve a partial folder only after a disconnect record. |
| run_act_comparison_5.py and outputs/act20k-temporal-ensemble/run_comparison.py | [run_comparison.py](../scripts/run_comparison.py) | Keep the subprocess, camera stamp, log checks, frame extraction and probe trace. Remove unrelated comparison modes. |
| scripts/run_policy.sh | [run_policy.sh](../scripts/run_policy.sh) | Keep the base checkpoint command. Require the trial session, manual confirmation in the launcher and a new Space press for each start. Remove the old automatic answer to the shell prompt. |
| matched_trial_screen.py, trial_camera_session.py, local_trial_video.py | [scripts](../scripts/) | Keep the placement display, shared camera buffers, freshness checks, simultaneous exports and deferred scoring. |
| block_to_bowl_rollout.py, rollout_probe.py, lerobot_patches.py | [scripts](../scripts/) | Retain alignment, per-send telemetry, gripper and wrist controls and powered return. Require a per-follower wrist profile, including for IDs other than the original. |
| paired60k/replay-dec13/run.py, benchmark_saved_demos.py and ghost_plan.py | [replay.py](../scripts/replay.py) | Reuse saved start and reference indices, video decoder, preprocessing and first-chunk metric. Evaluate one local checkpoint per invocation. Use both processor overrides for CPU testing. |
| Review and evidence tools | [runner](../runner/) and [analysis](../analysis/) | Preserve the archived excerpts, sanitized measurements, review labels and checks. The original excerpts describe the historical run. New session folders use the new launcher’s labels. |

The unscored records alone cannot establish success. The visual judgments are available in [trials.csv](../trials.csv) and can be independently reviewed in the [viewer](https://huggingface.co/spaces/ChaptTwoTonyStark/so101-trial-viewer). The deployed viewer is a separate project, hosted on Hugging Face.

This release excludes private device paths, calibration dumps, training media, weights, logs, previous pilot launchers and unrelated teleoperation and training utilities. The URDF and geometry derive from TheRobotStudio's SO-ARM100 project. See [source and attribution](../assets/so101/SOURCE.md) and [Apache 2.0 terms](../assets/so101/LICENSE). Only kinematic transforms are needed here, so mesh files are omitted. The original project code and documentation are distributed under the [Apache License 2.0](../LICENSE).
