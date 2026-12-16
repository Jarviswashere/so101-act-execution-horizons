# Inside the original trial code

These excerpts come from the project scripts associated with the three saved schedules. They preserve the original logic and relative filenames. Outer indentation has been removed where needed. These are isolated source excerpts for review. The live robot drivers, model files, device identifiers and local paths are omitted. Use [review.py](review.py) for an offline check.

## 1. Change how much of the prediction is used

The 80-step launcher checked its parent configuration, wrote a copy with one setting changed, shared the other files with the parent, then tested the queue on a synthetic observation. After one action, it expected 79 left in the queue. The 92-step launcher used the same block with 92 and 91 respectively. These are startup checks on synthetic input.

`run_64k_80_free20.py` · lines 7–28

```python
cfg=json.loads((policy/'config.json').read_text())
assert (cfg['chunk_size'],cfg['n_action_steps'],cfg['temporal_ensemble_coeff'])==(200,100,None)
p=policy.with_name('live-151-64000-exec80')
p.mkdir(exist_ok=True)
cfg['n_action_steps']=80
for src in policy.iterdir():
    dst=p/src.name
    if src.name=='config.json':
        if dst.exists():assert json.loads(dst.read_text())==cfg
        else:dst.write_text(json.dumps(cfg,indent=2))
    elif not dst.exists():dst.symlink_to(src.resolve(strict=True))
    else:assert dst.samefile(src)
m=ACTPolicy.from_pretrained(str(p)).to('mps').eval()
pre,post=make_pre_post_processors(m.config,pretrained_path=str(p))
assert (m.config.chunk_size,m.config.n_action_steps)==(200,80)
with torch.inference_mode():
    x=pre({k:torch.zeros(v.shape) for k,v in m.config.input_features.items()})
    y=post(m.select_action(x))
    assert torch.isfinite(y).all() and len(m._action_queue)==79
print('MPS verified 200/80',flush=True)
del m,pre,post,x,y
cells=list(range(1,21))
```

The other launcher retained the original 100-step configuration. Its name ends in “match80” because it used the starting photos from 80. The schedule and configuration confirm 100 actions executed. The source file's opening comment mentions 200/80, which is the reference condition.

`run_64k_100_match80.py` · lines 10–12

```python
cfg=json.loads((policy/'config.json').read_text())
assert (cfg['chunk_size'],cfg['n_action_steps'])==(200,100)
assert (policy/'model.safetensors').is_file()
```


`run_64k_100_match80.py` · lines 19–26

```python
cells=list(range(1,21))
refs={i:base/'20261214-140120-64000-exec80-free20-HD'/f'cell-{i:02d}/64000-exec80/overhead-start.jpg' for i in cells}
assert all(p.is_file() for p in refs.values())
(s/'trial-positions.yaml').write_text(yaml.safe_dump(cells))
(s/'placement-mode.txt').write_text('matched 200/80\n')
(s/'schedule.json').write_text(json.dumps(dict(policies={'64000':str(policy)},episodes=cells,references={i:str(p) for i,p in refs.items()},predict=200,execute=100,retries=False,score_later=True,local_hd=True),indent=2))
print(s,flush=True)
run_session(s,20,['64000'],{'64000':policy},[],False,run_trial,reference_positions=cells,reference_images=refs,score_later=True,local_hd=True)
```

## 2. Read the operator checklist

The panel takes its headings and prompts from [the checklist](TRIAL_CHECKLIST.md). In each batch there was one checkpoint label and scoring was deferred. This branch removed the generic reset questions and displayed the single-label reminder.

`matched_trial_screen.py` · lines 21–23

```python
def checklist_lines():
    return [line.removeprefix("## ").removeprefix("- [ ] ") for line in
            CHECKLIST.read_text().splitlines() if line.startswith(("## ", "- [ ] "))]
```


`matched_trial_screen.py` · lines 69–75

```python
lines = checklist_lines()
if score_later:
    lines = lines[:lines.index("Before resetting")] + [
        "N advances without scoring. Wait for return before resetting.",
        ("Restore the same block pose for the second checkpoint. Space starts each attempt."
         if len(labels)>1 else "Place the block for the next episode. Space starts each attempt.")]
next_label = "N next" if score_later else "N finish & score"
```

## 3. Confirm both feeds are current

The policy got a centre crop of the high-definition scene view. The two video panels used a smaller display size. Each camera had to pass recent timing checks before a manual start. In the camera scripts, `LATE_S` was 0.050 and `DROP_MAX` was 0.01. The pre-start camera check cannot verify timing throughout a trial.

`local_trial_video.py` · lines 7–12

```python
def policy_scene(rgb):
    if rgb.shape[:2] == (480,640):
        return rgb
    if rgb.shape[:2] != (1080,1920):
        raise ValueError(rgb.shape)
    return cv2.resize(rgb[:,240:1680],(640,480),interpolation=cv2.INTER_AREA)
```


`trial_camera_session.py` · lines 85–93

```python
if previous is not None:
    gaps.append(stamp - previous)
previous = stamp
if len(gaps) >= camera.fps * 5:
    fps = len(gaps) / sum(gaps)
    drops = sum(g > 1 / camera.fps + LATE_S for g in gaps)
    if camera.fps - 2 <= fps <= camera.fps + 1 and drops / len(gaps) <= DROP_MAX:
        healthy[path.name] = stamp
    gaps.clear()
```


`matched_trial_screen.py` · lines 111–125

```python
position_label = f"   Position {position}" if fixed_angle else ""
title = f"Trial {cell}/{cells}{position_label}   {title}   Autonomous   |   Overhead / wrist"
placement = "Match reference" if ref is not None else (
    f"Place block in cell {position} at fixed angle" if fixed_angle else "Place block")
while True:
    if (root / "stop").exists():
        raise RuntimeError("Camera stream stopped. End the session and check the feeds.")
    good = all(time.perf_counter() - healthy.get(k, 0) < 12 for k in cameras)
    prompt = (f"{placement}. At cutoff, hands clear: Space to start. Esc to end."
              if good else "Checking live camera rates...")
    key = display(cameras, title, prompt, lines, ref)
    if key == 27:
        return
    if good and key == 32:
        break
```

## 4. Save the evidence

The probe stored the requested position and latest joint reading on the same row, with a timestamp after sending the command. A request can be limited by the controller. A joint reading reflects the latest observation before that command.

`rollout_probe.py` · lines 53–72

```python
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
    ROWS.append([time.perf_counter() - T0]
                + [float(action[k]) for k in keys]
                + [LAST_PRESENT.get(k, float("nan")) for k in keys])
    ROWS_KEYS[:] = keys
    return sent
```

The session code checked the final frame and the presence of telemetry. It did not classify the outcome from pixels.

`matched_trial_screen.py` · lines 49–65

```python
def verify_evidence(attempt):
    video = cv2.VideoCapture(str(attempt / "cameras.mp4"))
    try:
        last = int(video.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
        if last < 1:
            raise RuntimeError(f"Empty trial video in {attempt}")
        video.set(cv2.CAP_PROP_POS_FRAMES, last)
        ok, frame = video.read()
        if not ok or frame.shape[:2] != (360, 960):
            raise RuntimeError(f"Cannot read final two-view frame in {attempt}")
    finally:
        video.release()
    with (attempt / "telemetry.csv").open() as file:
        rows = csv.DictReader(file)
        if not all(k in (rows.fieldnames or ()) for k in
                   ("t_s", "goal gripper.pos", "present gripper.pos")) or not next(rows, None):
            raise RuntimeError(f"Missing joint trace in {attempt}")
```

## 5. Separate record completion from scoring

The operator could finish a run without scoring it. This explains how the completion list can have all 20 entries even though the underlying files say `unscored`.

`matched_trial_screen.py` · lines 214–221

```python
if score_later:
    score = {"status": "unscored"}
if decision != "s":
    (attempt / "score.json").write_text(json.dumps(score, indent=2))
completed.append(entry)
pending = session / "completed.tmp"
pending.write_text(json.dumps(completed, indent=2))
pending.replace(session / "completed.json")
```

The separate end-of-run check compares six joint positions to the measured start. A maximum error within three local units meant the return was verified. It does not indicate placement success.

`block_to_bowl_rollout.py` · lines 270–281

```python
# Sample while torque is still on, before the disconnect.
for _ in range(16):
    obs = hw.robot_wrapper.get_observation()
    measured = {k: float(obs[k]) for k in START}
    error = max(abs(measured[k] - hw.initial_position[k]) for k in START)
    if error <= 3:
        break
    time.sleep(.05)
result = dict(start=hw.initial_position, returned=measured,
              max_error=error, verified=error <= 3)
(file.parent / "return-pose.json").write_text(json.dumps(result))
print("Measured return", result, flush=True)
```
