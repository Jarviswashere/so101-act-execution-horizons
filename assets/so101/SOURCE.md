# SO-101 model files

Source: https://github.com/TheRobotStudio/SO-ARM100, folder `Simulation/SO101/`
Commit: 5f6d2b876a53a4872e405b991dd925556c9e38a4 (2026-09-23)
Licence: Apache-2.0, copy in `LICENSE` next to this file.

Files: `so101_new_calib.urdf` and the 13 STL meshes it uses, in `assets/`. Not changed.

Why this file: in "new calib" every joint's zero is the middle of its range, the same zero
LeRobot's degrees mode uses. LeRobot's `lerobot_find_joint_limits.py` points at this same file.
The README there says the gripper is not mapped to LeRobot's 0..100 yet, so the jaw opening we
draw is only a picture.
