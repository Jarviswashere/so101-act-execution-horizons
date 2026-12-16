# When should a robot replan?

**60 physical trials · SO-101 · Action Chunking with Transformers**

[Watch all 60 trials](https://huggingface.co/spaces/ChaptTwoTonyStark/so101-trial-viewer) · [Dataset and videos](https://huggingface.co/datasets/ChaptTwoTonyStark/so101-act-execution-horizons) · [Methods](analysis/README.md) · [Cite this work](CITATION.cff) · [Original trial screen and checklist](runner/README.md)

My SO-101 had one job. Pick up a white block and drop it into a green bowl.

I had trained it to predict 200 actions at a time. Before recording more demonstrations, I wanted to see what happened if I changed **how many of those actions it executed before looking again**.

I froze the 64k checkpoint and changed `n_action_steps`. At 80, the arm discarded 120 predicted actions every time it got a new plan. That sounded like a terrible idea. Then it went 20 for 20.

![Offline closures retained at 80, 92 and 100 versus physical bowl placements](docs/offline-vs-physical.png)

| Executed in session order | Predicted | Replay closures retained | Block in bowl | Missed slots | Median plan interval |
| ---: | ---: | ---: | ---: | --- | ---: |
| 80 | 200 | 174/185 | 20/20 | None | 3.410 s |
| 92 | 200 | 185/185 | 18/20 | 12, 15 | 3.911 s |
| 100 | 200 | 185/185 | 17/20 | 8, 11, 19 | 4.244 s |

The laptop scored the first plan. The arm got another look. The two columns answer different questions.

**What the numbers mean.** I labelled final placements from video after the session. Every saved runner score was `unscored`. A recovery within the same uninterrupted run counts. No operator restart was counted as a recovery. At 100 steps, [trial 18](https://huggingface.co/datasets/ChaptTwoTonyStark/so101-act-execution-horizons/resolve/main/videos/exec100/trial-18.mp4) delivered fresh air, came back and got the block. It scored one placement. A complete first-grasp rate is unavailable.

## Pick a reproduction path

| Goal | Inputs | Hardware |
| --- | --- | --- |
| Recalculate the article and inspect trial labels | This checkout | Python 3.9+ standard library |
| Review the recordings independently | Public videos or viewer | Browser or local player |
| Repeat inference on the 240 original starts | Original demonstrations, calibrated geometry, processor files and weights | Python 3.12, CPU or Apple MPS |
| Run new trials | A compatible policy, your own calibrated rig and measured limits | Apple Silicon, two cameras, SO-101 follower |

The full trial software is here. The original training recordings, private checkpoint binaries, serial identifiers and calibration files stay outside Git. With a different checkpoint you can repeat the protocol, but you should expect different numbers.

## 1. Recalculate the results in under a minute

From the root of this repository, run these commands with ordinary Python, without `-O`. The analysis uses assertions for integrity checks.

```bash
python3 analysis/check.py
python3 runner/review.py --execute 100 --trial 8
```

The first command recomputes the offline scores, geometry estimates, placement counts, photo offsets and timing from the archived tables. The second cross-checks the 60 records and prints the details for one miss. Look for 185 passes at 64k, the three placement counts above and median command gaps around 41.7 ms inside a plan and 148.1 ms at inferred boundaries.

You can also download the [dataset](https://huggingface.co/datasets/ChaptTwoTonyStark/so101-act-execution-horizons/tree/main) to a separate directory and verify all 60 video checksums.

```bash
hf download ChaptTwoTonyStark/so101-act-execution-horizons --repo-type dataset --local-dir data/bench
python3 runner/review.py --root data/bench --verify-videos
```

For an independent review, hide the existing outcome column. Watch the full clip through the stop, record final placement and flag uncertain cases. Compare against [trials.csv](trials.csv) only after labelling. The overhead view is on the left. Use the wrist view to separate a grasp from a successful delivery.

## 2. Set up the trial software

The reference platform is Apple Silicon, macOS, Python 3.12, LeRobot 0.6.1, PyTorch 2.11 and OpenCV with a GUI. The dependency snapshot includes macOS-only packages. The statistics commands above have no such dependency.

```bash
brew install uv ffmpeg@8
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --no-deps -r requirements.lock
export DYLD_LIBRARY_PATH="$(brew --prefix ffmpeg@8)/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
python -m unittest discover -s tests
python -c 'import cv2; print(cv2.__version__, cv2.currentUIFramework())'
```

The lock lists the complete working environment, including both OpenCV distributions. A live run requires a working Cocoa window. If the UI backend is empty, reinstall the pinned GUI wheel last with `uv pip install --reinstall --no-deps opencv-python==5.0.0.93` and repeat the check. The original environment printed duplicate AVFoundation class warnings from PyAV and OpenCV. Verify both live streams and local video writing before connecting the arm.

## 3. Check your policy without moving anything

Point `CKPT` at a trusted, local LeRobot pretrained directory. It needs config.json, model.safetensors, policy_preprocessor.json, policy_postprocessor.json and their normalization state files. [Example configuration](config/policy.example.json) · [Original file hashes](config/checkpoint.sha256)

```bash
export CKPT="$PWD/checkpoints/parent"
for n in 80 92 100; do
  python scripts/trials.py --checkpoint "$CKPT" --execute "$n"
done
```

The launcher defaults to CPU and exits after a synthetic observation. It creates a temporary config for each setting, shares the same weights by symlink, and checks for six finite commands. The queue should hold **79, 91 and 99 actions** after one command. Use `--device mps` to test the live inference backend offline. This is a software check. It cannot validate task performance.

The parent must use ACT, 200 predictions, 100 executed steps and temporal ensembling off. Inputs are one six-value joint state, an RGB scene frame at 640×480 and an RGB wrist frame at 1280×720. Output is six joint targets. The historical model used a ResNet-18 backbone.

## 4. Repeat offline inference

This step requires the original 24 Hz LeRobot dataset with episode metadata, Parquet states and actions, and both original RGB streams. The stitched trial videos on Hugging Face cannot substitute for these demonstrations. Use the calibration associated with the recorded arm. Write each run to a new file.

```bash
python scripts/replay.py --checkpoint "$CKPT" --dataset data/original-demos \
  --calibration data/original-follower.json --device cpu --output outputs/replay64.csv
python scripts/verify_replay.py outputs/replay64.csv
```

For a quick check, pass `--limit 2` to replay and choose a separate output. Verification requires all 240 starts. The same replay tool can evaluate other compatible checkpoints. The verifier compares specifically with the original 64k record.

I replayed 240 windows from 176 demonstrations, 20 windows per cell. The parent had seen these recordings in training. They helped select a checkpoint, so they cannot measure held-out generalization. Across the four longer-prediction candidates, the lowest mean absolute action error gave 106 closure passes at 65k. The 64k checkpoint gave 185. The earlier 100-step parent gave 205. I chose 64k to investigate the longer-prediction branch.

The scorer resets ACT at each saved observation and checks the first 100 predicted actions. A candidate must cross from at least 22 gripper units to below 22 for three samples, with an estimated closing height no more than 40 mm above the reference. The first qualifying close passes within 20 mm and 0.75 s of the recorded close. For cutoff N, all three samples must fit. At 80, five closes had started without finishing confirmation and six had yet to start. This calculation never generates the next plan.

## 5. Run a new hardware session

**Live mode can move the arm, including alignment and a powered return.** The packaged code has been tested offline. A physical commissioning run is still required. Read [the checklist](TRIAL_CHECKLIST.md), [rig controls](scripts/lerobot_patches.py) and [the initial pose and rollout](scripts/block_to_bowl_rollout.py) first. Use an independent physical cutoff and keep the work envelope clear. A keyboard stop depends on software and camera responsiveness.

1. Set up and calibrate your follower with LeRobot. Use the saved calibration ID and serial port. Confirm the joint convention is normalized, with `use_degrees=false`. Review the original start pose, alignment tolerances, gripper settings and return path against your rig.
2. Copy `.env.example` to `.env` and fill in your local values. The wrist profile requires independently verified camera clearance in encoder ticks and the actual homing offset for motor 5. The ID must match the calibrated follower. Missing or inconsistent profiles are rejected. Never widen limits just to pass a check.
3. Adjust [cameras.yaml](config/cameras.yaml) for your devices and verify the image orientation, crop, exposure, block and bowl positions. The original overhead capture was 1920×1080, centre-cropped and reduced to 640×480. The second stream was reduced to 1280×720. Both feeds stay open across the session. Allow room for HD recordings.
4. Inspect both views and test the recording path before any live run. Use a compatible 200/100 policy and the MPS check above.

```bash
set -a
source .env
set +a
python scripts/check_cameras.py --list
python scripts/check_cameras.py --seconds 60
python scripts/trials.py --checkpoint "$CKPT" --execute 80 --device mps
```

Run each batch separately. The live path uses MPS, synchronous ACT, a 24 Hz target, a relative target cap of 20 and manual termination. Each batch prints its session directory. Save the first directory for the last batch.

```bash
python scripts/trials.py --live --checkpoint "$CKPT" --execute 80
```

Place the block by hand for each trial. After the 20 slots, run the next batch with fresh placements.

```bash
python scripts/trials.py --live --checkpoint "$CKPT" --execute 92
```

For 100, replace the example directory below with the completed 80-step directory. The runner checks the parent hashes and 20 start images, then displays each reference beside the live views. Match the block by hand.

```bash
export RUN80="$PWD/outputs/YYYYMMDD-HHMMSS-exec80"
python scripts/trials.py --live --checkpoint "$CKPT" --execute 100 --references "$RUN80"
```

| Control | Meaning |
| --- | --- |
| READY | Confirm the live session after checking the physical cutoff and workspace |
| Space | Start a slot when feeds are healthy and hands are clear |
| N | Finish and advance without assigning a score. Wait for return and disconnection |
| S | Mark the slot skipped. Exclude it from completed outcomes |
| Esc | Request a stop or leave the session. Confirm actual device state |
| H | Only at the explicit support prompt, after the arm is physically supported, permit torque release |

### Inspect and resume

Each session contains schedule.json, trial-positions.yaml, placement-mode.txt, completed.json and numbered cell folders. A cell is an ordered slot, not a guarantee of a unique physical placement. Each attempt records cameras.mp4, overhead-start.jpg, rollout.log, telemetry.csv, score.json and local camera exports. Preserve outputs/probe with the session because the telemetry links point there.

```bash
python scripts/review_session.py "$RUN80"
```

This creates review.csv once. It leaves score.json untouched. Fill in first grasp, recovery, placement and notes after watching the videos. The full trace duration includes setup and return. Treat skipped, interrupted and ambiguous slots separately.

To resume a session from this launcher, repeat its live command with `--resume /path/to/session`, keeping the same parent, references, calibration and settings. The launcher validates the completion prefix. It preserves an interrupted folder only when a disconnect is logged. Inspect missing evidence manually. Never resume an active process.

The original 92-step session starting at 14:41:24 was interrupted at slot 3. That was a separate batch. The reported 18/20 comes from the complete batch starting at 14:48:48. See the session column in [physical.csv](analysis/physical.csv).

## What I would change in a replication

I ran 80 first, then 92, then 100. Some 80-step positions repeated. The 92-step starts were fresh. At 100 I matched the 80-step photos by eye. The median centre offset was 1.12 pixels at 480×360, with no guarantee of equal angle or joint pose. All 60 trials logged timing warnings. I stopped each run manually without a common timeout.

The three additional misses at 100 are worth investigating. One session cannot establish that 80 caused the difference or that changing prediction from 100 to 200 fixed the original hesitation. For a stronger test, randomize execution length within each marked pose, use a common timeout, repeat across sessions and report first grasps, recoveries, placements and time separately. The included runner preserves the original batch order by convention.

[ACT](https://roboticsproceedings.org/rss19/p016.html) introduced action chunking for this class of manipulation policies. [PACE, Figure 4](https://arxiv.org/html/2606.00537v4#S4.SS4) studies execution length across tasks. This project compares three fixed cutoffs. It does not implement or validate adaptive PACE.

[How the original scripts were packaged](docs/provenance.md) · [Test report](docs/verification.md) · [LeRobot ACT implementation](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/policies/act/modeling_act.py)

## Citation and license

Robo Labs (2026). *When Should a Robot Replan? 60 Real-World Trials with ACT* (v0.1.0) [Software]. [GitHub](https://github.com/Jarviswashere/so101-act-execution-horizons).

Use [CITATION.cff](CITATION.cff) for citation metadata. If you use the recordings or placement labels, please also link to the [60-trial dataset](https://huggingface.co/datasets/ChaptTwoTonyStark/so101-act-execution-horizons).

The original software and documentation are licensed under the [Apache License 2.0](LICENSE). [Model attribution](assets/so101/SOURCE.md) covers the third-party robot description and derived geometry. The software license does not grant additional rights to the trial recordings, images, datasets or model weights.
