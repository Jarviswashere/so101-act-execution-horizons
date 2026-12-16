# Verification report

The test platform was macOS on Apple Silicon with Python 3.12.13. The review used a fresh virtual environment installed from the local package cache with the pinned dependencies. Neural inference ran on CPU. No motor command was issued.

| Test | Result |
| --- | --- |
| Unit and simulated protocol suite | 48 passed. This includes a simulated 20-slot screen, incomplete parents, unchanged weights, interruption handling, wrist profiles, cropping and three-sample closure checks. |
| Actual 64k checkpoint, synthetic two-camera inputs | Six finite outputs and 79, 91 and 99 actions remaining after the first command at 80, 92 and 100. |
| Original 64k checkpoint and original 24 Hz recordings | All 240 starts matched the recorded decisions and close indices. Numeric errors and mean action error matched within the verifier tolerance. |
| First-plan cutoff analysis | 174, 185 and 185 of the same 185 successful windows fit. |
| Video integrity | SHA-256 matched all 60 released clips. This checks file identity. Outcome labels still require human review. |
| Physical session metadata | The session collector matched all 60 saved runner statuses and telemetry row counts against physical.csv. |
| Archived evidence | The standard-library analysis and three-table cross-check reproduced all three physical totals. |
| Recording smoke test | Encoded and reopened four synthetic frames at each of 1920×1080, 640×480 and 640×360 using the local AVC encoder. |
| Static checks | Ruff on scripts and tests, Python compilation, and bash syntax validation for the rollout wrapper. |

## Repeat the checks

Run from the repository root after setup. Python assertions must remain enabled.

```bash
python -m unittest discover -s tests
python -m compileall -q scripts tests runner analysis
bash -n scripts/run_policy.sh
python analysis/check.py
python runner/review.py --execute 100 --trial 8
```

If Ruff is installed, run `ruff check scripts tests` and `ruff format --check scripts tests`. The README gives separate commands for the private checkpoint and original recordings.

## Limits

The cleaned launcher has not been run on a powered robot. Live camera rates, alignment, actual wrist clearances, MPS inference timing, emergency interruption and powered return must be checked on the target rig. The virtual environment exposed the Cocoa backend. PyAV and OpenCV emitted macOS duplicate AVFoundation class warnings. Synthetic video round trips succeeded, but do not establish live camera stability. The model replay used the 64k checkpoint only. Other checkpoints are represented by the archived measurement tables.
