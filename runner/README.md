# How I ran and checked the 60 trials

I used the same two-camera screen to place the block, start each run and monitor the arm. Look closely at the two overhead images below. I was trying to put the block back where it had been in the earlier trial. The estimated centres were just 1.5 pixels apart, but only the earlier run finished with the block in the bowl.

![Reconstructed screen using the first frame of trial 8 at 100 and its reference from 80](preview.png)

*Reconstruction of trial 8 at 200/100. The left and middle views come from the first recorded frame. The inset is the original [200/80 start photo](references/trial-08.jpg) that the runner used as a placement guide. The prompts reproduce the placement screen. The first frame was recorded after the manual cue, so this image cannot establish precisely what the operator saw when pressing Space.*

## Follow one run

1. Compare [trial 8 at 80](https://huggingface.co/datasets/ChaptTwoTonyStark/so101-act-execution-horizons/resolve/main/videos/exec80/trial-08.mp4) with [trial 8 at 100](https://huggingface.co/datasets/ChaptTwoTonyStark/so101-act-execution-horizons/resolve/main/videos/exec100/trial-08.mp4). Watch the wrist as the gripper moves away from the mat, then check the bowl overhead.
2. Find the two rows with `trial = 8` and `execute = 80` or `100` in [the trial index](../trials.csv). Read `outcome` for the video review and `runner` for the original software status.
3. Use the same two keys in [physical.csv](../analysis/physical.csv) for the starting joint readings, estimated block positions and slow-loop warnings. Trial 8 at 92 had a fresh start. It belongs to a different comparison.
4. For a different kind of outcome, watch [trial 18 at 100](https://huggingface.co/datasets/ChaptTwoTonyStark/so101-act-execution-horizons/resolve/main/videos/exec100/trial-18.mp4). The arm went to the bowl empty-handed, returned for the block and placed it. One continuous run, one placement. Counting only the first grasp would answer a different question.

## What the operator saw

The [original checklist](TRIAL_CHECKLIST.md) is the project file used by the trial window. It has six reminders before starting and three before resetting. The three selected batches all used a single checkpoint label and `score_later=True`. That setting left the six starting reminders in place and replaced the reset section with two lines.

> N advances without scoring. Wait for return before resetting.
> Place the block for the next episode. Space starts each attempt.

The operator started each trial manually. The session code checked recent camera timing before accepting a start. During motion the panel showed elapsed time and offered N to move on, S to skip and Esc to end. It checked the final two-view frame and the presence of a joint trace before marking the trial complete. **Complete and successful were separate decisions.** All 60 original score files say `unscored`. Placement labels came from reviewing the videos later.

The checklist is a reminder sheet. It cannot establish that every item was met. There was no common timeout, no fixed block angle and no full first-grasp score. Each batch allowed the arm to make another grasp within one continuous trial. Operator retries were disabled in the schedules. Every rollout contained timing warnings despite the initial camera checks.

## The three launchers

| Batch order | Original project script | Policy queue | Starting position |
| --- | --- | --- | --- |
| 1 | `run_64k_80_free20.py` | Use 80 of 200 | Free placement, including some repeated positions |
| 2 | `run_64k_92_free20.py` | Use 92 of 200 | Fresh placements |
| 3 | `run_64k_100_match80.py` | Use 100 of 200 | Match the corresponding [start photo from 80](references/) by hand |

The schedules agree on 20 numbered trials per batch, local recording, deferred scoring and no operator retries. The checkpoint directories resolve to the same weight file. The saved policy configurations match after removing `n_action_steps`. Temporal ensembling was off. All three batches used manual stops and a 24 Hz control target. The video files have their own clock.

[Read the original code excerpts](source.md) for queue checks, camera timing, prompts, logging and score handling. The excerpts preserve the relevant logic from the project files. They are not a standalone hardware launcher. The records do not contain a frozen copy of the full software environment for every run.

## Check the downloaded files

Run from the dataset root using Python 3.9 or later. The first command uses the standard library and requires only `runner/`, `trials.csv` and `analysis/physical.csv`. It checks all 60 row identities, prints the placement totals, then shows the selected trial and the checklist as displayed. The second command also checks the 60 downloaded MP4s against their SHA-256 hashes.

```sh
python3 runner/review.py --execute 100 --trial 8
python3 runner/review.py --root data/bench --verify-videos
```

To recreate the panel, install NumPy and OpenCV with H.264 support. This command uses the selected local recording and saves a new PNG. It will not overwrite a file.

```sh
python3 runner/review.py --root data/bench --execute 100 --trial 8 --panel trial-08.png
```

[review.py](review.py) is a new offline reader adapted from the original panel. It never opens cameras or a robot connection. It uses the existing labels. For replay calculations and the timing analysis, use [check.py](../analysis/check.py).

## How to read the checks

[run_checks.csv](run_checks.csv) contains one row per physical trial, joined by `execute` and `trial`.

| Columns | Source and meaning |
| --- | --- |
| `predict`, `execute`, `checkpoint`, `trial` | Batch schedule and completion list. The label `64000` without a suffix is the 100-step run. Numbers 1–20 indicate order within a batch. |
| `reference` | The saved start photo for the corresponding 80-step trial, copied here for each 100-step run. Blank for free placements. |
| `runner` | Value of `status` in the saved trial score file. |
| `operator_end` | A value of 1 means the rollout log contained the operator-end marker. This gives no information about whether the placement succeeded. |
| `return_max_error`, `return_verified` | The return record measures the largest absolute difference between the six starting and returned joint readings, in local robot units. All 60 were within the runner's threshold of three. This compares the arm with its own start in each trial, never with another trial. |

The release check matched all 60 recorded clip sources, schedule entries, completion records, status files, operator-end messages, telemetry row counts and return checks to the project records. The summary preserves the checks without distributing private machine paths or raw device logs.
