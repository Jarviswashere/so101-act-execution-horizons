#!/usr/bin/env bash
# Internal process. The session launcher obtains operator confirmation and the
# two-camera screen requires a fresh Space press for every rollout.
set -euo pipefail
cd "$(dirname "$0")/.."
ARM_DIR="$PWD"
[[ "$#" -eq 2 && "$1" == block-to-bowl-checkpoint ]] || exit 2
: "${SO101_TRIAL_CAMERA_DIR:?Start via trials.py}"
: "${BLOCK_TO_BOWL_TRIAL_VIDEO:?Missing recording path}"
: "${FOLLOWER_ID:?Missing calibration ID}" "${FOLLOWER_PORT:?Missing serial port}"
: "${TRIAL_PYTHON:?Start via trials.py}"
POLICY="$(cd "$2" && pwd)"
test -f "$POLICY/model.safetensors"
STAMP="$ARM_DIR/.state/cameras_ok"
if [ ! -f "$STAMP" ] || [ $(( $(date +%s) - $(cat "$STAMP") )) -gt 1800 ]; then
  echo "REFUSED: camera check missing or older than 30 min. Run: scripts/check_cameras.py" >&2; exit 1
fi
CAMERAS=$("$TRIAL_PYTHON" "$ARM_DIR/scripts/cameras_arg.py")


exec "$TRIAL_PYTHON" "$ARM_DIR/scripts/block_to_bowl_rollout.py" \
  --strategy.type=base --policy.path="$POLICY" --policy.device=mps \
  --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" \
  --robot.use_degrees=false --robot.max_relative_target=20 --robot.cameras="$CAMERAS" \
  --task="Pick up the block and put it in the bowl" --duration=0 --fps=24 \
  --display_data=false --return_to_initial_position=false
