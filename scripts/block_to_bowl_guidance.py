"""Camera-guided pickup for follower_a, the white block and the green bowl.

Geometry is specific to the December 3 camera mounts and follower calibration.
Images are RGB. Heights are URDF base-frame metres, not clearance above the mat.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from so101_model import JOINTS, TCP_LINK

KEYS = [name + ".pos" for name in JOINTS]
HOVER = 0.040
GRASP_HEIGHT = -0.014
CARRY_HEIGHT = 0.065
# Fit using overhead block pixels (480 x 360) and measured follower positions
# at closure in 125 clean demonstrations. Used for coarse approach only.
TABLE_XY = np.array([[0.04658, 1.52120], [1.40868, 0.24977]]) / 1000
TABLE_ORIGIN = np.array([-0.01040, -0.39087])
# Wrist optical axes expressed in the TCP frame, estimated from pre-contact
# block tracks in trials 9–17. Only the direction is used for small corrections.
OPTICAL_AXES = np.array([[0.0145, -0.9999], [0.8515, 0.0096], [0.5242, 0.0122]])


def contours(mask):
    return cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]


def overhead(rgb):
    image = cv2.resize(rgb, (480, 360), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    green = cv2.inRange(hsv, (30, 100, 90), (78, 255, 255))
    # Thin patches of green mat can join the rim in this color range and
    # inflate its enclosing circle even when the bowl has not moved.
    green = cv2.morphologyEx(
        green, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    bowls = [
        cv2.minEnclosingCircle(c) for c in contours(green) if 3800 < cv2.contourArea(c) < 11500
    ]
    bowl = None
    if len(bowls) == 1:
        (x, y), radius = bowls[0]
        if 42 < radius < 63 and np.linalg.norm([x - 252, y - 240]) < 25:
            bowl = np.array([x, y, radius])
    white = cv2.inRange(hsv, (0, 0, 210), (180, 65, 255))
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    blocks = []
    for c in contours(white):
        (x, y), (w, h), _ = cv2.minAreaRect(c)
        if (
            58 < x < 215
            and 65 < y < 212
            and 230 < cv2.contourArea(c) < 735
            and min(w, h) > 0.7 * max(w, h)
        ):
            blocks.append(np.array([x, y]))
    orange = cv2.inRange(hsv, (0, 100, 85), (24, 255, 255))
    tips = [c for c in contours(orange) if cv2.contourArea(c) > 22]
    tip = None
    if tips:
        points = max(tips, key=cv2.contourArea).reshape(-1, 2)
        tip = np.median(points, axis=0)
    return blocks[0] if len(blocks) == 1 else None, bowl, tip


@dataclass
class Wrist:
    center: np.ndarray
    size: np.ndarray
    angle: float
    full: bool
    tips: np.ndarray | None

    def target(self, height):
        # The block projects further beyond the tips at hover than at contact.
        tip = self.tips.mean(axis=0)
        offset = np.interp(height, [-0.025, 0, HOVER], [-5, 10, 29])
        return tip + [offset, 0]

    def around_block(self):
        if self.tips is None:
            return False
        x, y = self.center
        upper, lower = self.tips
        # Check that both pads reach the block and straddle its centre.
        return (
            abs(x - upper[0]) < self.size[0] * 0.43
            and abs(x - lower[0]) < self.size[0] * 0.43
            and upper[1] < y - self.size[1] * 0.25
            and lower[1] > y + self.size[1] * 0.25
        )


def wrist_view(rgb):
    im = cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA)
    r, g, b = cv2.split(im.astype(np.float32))
    # Thresholds admit both neutral and blue-tinted recordings.
    white = (
        (np.minimum(b, g) > 105)
        & (np.maximum.reduce([b, g, r]) > 155)
        & (r > 0.63 * b)
        & (g > 0.5 * r)
    ).astype(np.uint8)
    mask = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    candidates = []
    for c in contours(mask):
        (x, y), (w, h), angle = cv2.minAreaRect(c)
        if (
            x < 76
            or not 300 < w * h < 13500
            or min(w, h) < 0.52 * max(w, h)
            or cv2.contourArea(c) < 0.60 * w * h
        ):
            continue
        left, top, width, height = cv2.boundingRect(c)
        full = min(left, top, 320 - left - width, 180 - top - height) > 1
        candidates.append(
            Wrist(np.array([x, y]), np.array([width, height]), (angle + 45) % 90 - 45, full, None)
        )
    orange = (r > 1.2 * g) & (r > 1.25 * b) & (r > 90)
    pads = []
    for lo, hi in [(35, 91), (120, 180)]:
        ys, xs = np.where(orange[lo:hi, 80:151])
        if len(xs) < 25:
            break
        edge = np.percentile(xs, 98)
        pads.append([edge + 80, np.median(ys[xs >= edge - 2]) + lo])
    block = candidates[0] if len(candidates) == 1 else None
    if block is not None and len(pads) == 2:
        block.tips = np.array(pads)
    # Sample around the held block. A sliver of bowl at the frame edge is
    # insufficient. Both this test and overhead centering must pass to release.
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    bowl = cv2.inRange(hsv, (32, 42, 115), (86, 255, 255))
    patches = [(148, 45), (190, 115), (180, 155), (205, 90), (245, 105)]
    seen = sum(np.mean(bowl[y - 4 : y + 5, x - 4 : x + 5] > 0) > 0.75 for x, y in patches)
    return block, seen >= 3


def limited(vector, maximum):
    return vector * min(1.0, maximum / max(1e-9, np.linalg.norm(vector)))


class BowlGuidance:
    def __init__(
        self, model, hover_only=False, outward=False, align_hover=False, *, cell01_staged=False
    ):
        self.cell01_staged = cell01_staged
        if cell01_staged:
            from cell01_overhead import measure, table_target
            from cell01_wrist_measure import cell01_hover_view, cell01_wrist_view

            self.scene_measure = measure
            self.cell_target = table_target
            self.hover_view = cell01_hover_view
            self.contact_view = cell01_wrist_view
            self.stage_command = None
            self.stage_clock = None
            self.stage_stamps = (-np.inf, -np.inf)
            self.stage_last_pair = None
            self.stage_contact = False
        self.align_hover = align_hover
        self.settled_z = None
        self.outward = outward
        self.hover_only = hover_only
        self.approach_command = None
        self.height_samples = []
        self.hover_pose = None
        self.wrist_acquired = False
        self.errors = []
        self.model = model
        self.phase = "locate"
        self.target_xy = None
        self.pickup_pixel = None
        self.bowl = None
        self.count = 0
        self.since = None
        self.last_frame = (-1.0, -1.0)
        self.height = HOVER
        self.left_rest = False
        self.close_target = None
        self.descent_command = None
        self.failed_grasps = 0
        self.relocate_after_retract = False
        self.grasp_started = None
        self.lift_xy = None
        self.retract_xy = None
        self.release_pose = None

    def enter(self, phase):
        self.phase = phase
        self.count = 0
        self.since = None
        if phase == "grasp":
            self.grasp_started = None
        elif phase == "descend":
            self.descent_command = None

    def stable(self, condition, frames=3):
        self.count = self.count + 1 if condition else 0
        return self.count >= frames

    def retry_pickup(self, xy):
        # Only called at the pickup pose, before lifting. A block pushed by
        # one jaw can move far enough that its previous pixel is misleading.
        self.failed_grasps += 1
        self.retract_xy = xy.copy()
        self.relocate_after_retract = True
        self.enter("retract")

    def grasp_confirmed(self, opening, view, now):
        # A stalled motor can also mean one pad hit the mat or an edge.
        if not (18 <= opening <= 20 and opening - self.close_target >= 3):
            self.since = None
            self.count = 0
            return False
        if self.since is None:
            self.since = now
        visible = view is not None and view.full and view.around_block()
        return self.stable(visible) and now - self.since >= 0.5

    def move_tip(self, q, delta, roll_deg=0.0):
        # Local damped IK. Preserve gripper pitch as the tip moves. Limit
        # each step and check the achieved height before accepting it.
        pose = self.model.link_poses(q)[TCP_LINK]
        cols = []
        for i in range(5):
            trial = q.copy()
            trial[i] += 0.1
            moved = self.model.link_poses(trial)[TCP_LINK]
            # Rotation about the two tool axes perpendicular to wrist roll.
            angular = cv2.Rodrigues(pose[:3, :3].T @ moved[:3, :3])[0].ravel()
            cols.append(np.r_[moved[:3, 3] - pose[:3, 3], angular * 0.07] / 0.1)
        jac = np.column_stack(cols)
        # Wrist roll axis is opposite TCP z in this URDF.
        wanted = np.r_[limited(delta, 0.003), 0.0, 0.0, -np.deg2rad(roll_deg) * 0.07]
        dq = np.linalg.solve(jac.T @ jac + np.eye(5) * 1e-7, jac.T @ wanted)
        result = q.copy()
        result[:5] = np.clip(q[:5] + limited(dq, 1.8), -100, 100)
        if self.model.tcp(result)[2] < pose[2, 3] + min(0.0, delta[2]) - 0.00025:
            return q.copy()
        return result

    def wrist_translation(self, view, pose, z):
        offset = view.center - view.target(z)
        optical = pose[:3, :3] @ OPTICAL_AXES
        # A clipped block provides a direction but an unreliable centre.
        limit = 0.002 if view.full else 0.001
        return limited(np.linalg.pinv(optical[:2, :].T, rcond=0.2) @ offset * 0.00030, limit)

    @staticmethod
    def wrist_centered(view, z):
        return (
            view is not None
            and view.tips is not None
            and view.full
            and np.all(np.abs(view.center - view.target(z)) <= [13, 12])
            and abs(view.angle) <= 15
        )

    def level_hover_step(self, xy, z, roll=0.0):
        nominal = self.model.tcp(self.hover_pose)
        dz = self.commanded_hover_z - nominal[2]
        if self.align_hover and self.settled_z is not None:
            height_error = self.settled_z - z
            # Adjust the loaded target from measured height. Reference the
            # original command each time so repeated samples cannot wind it up.
            dz += np.clip(1.5 * height_error, -0.0015, 0.0015)
            if abs(height_error) > 0.00035:
                xy = np.zeros(2)
                roll = 0.0
            else:
                xy = limited(xy, 0.001)
        return self.move_tip(self.hover_pose, np.r_[xy, np.clip(dz, -0.0005, 0.0005)], roll)

    def overhead_offset(self, scene):
        block, _, gripper = overhead(scene)
        # The block stays on the mat until pickup. Keep its last confirmed
        # pixel when the gripper obscures it, but always observe the gripper.
        if self.pickup_pixel is None or gripper is None:
            return None
        if block is not None and np.linalg.norm(block - self.pickup_pixel) <= 8:
            self.pickup_pixel = block
        return self.pickup_pixel - gripper

    def outward_target(self, held):
        nominal = self.model.tcp(held)
        radius = np.linalg.norm(nominal[:2])
        if radius < 0.05:
            return None
        radial = nominal[:2] / radius
        target = self.move_tip(held, np.r_[0.002 * radial, 0.0])
        target[0] = held[0]
        travel = self.model.tcp(target) - nominal
        if travel[:2] @ radial < 0.0005 or abs(travel[2]) > 0.00025:
            return None
        return target

    @staticmethod
    def radial_pitch(pose):
        radius = pose[:2, 3]
        radial = radius / max(np.linalg.norm(radius), 1e-6)
        return np.arctan2(pose[:2, 2] @ radial, -pose[2, 2])

    def cell_level_step(self, q, xyz, xy_step, roll=0.0):
        # At this cell the 8 successful descents pass through 50--65 mm with
        # tool z inclined 6--10 degrees radially outwards and wrist roll fixed.
        # Let shoulder pan turn the wrist with the arm during the level transit.
        held = self.stage_command
        pose = self.model.link_poses(held)[TCP_LINK]
        pitch = self.radial_pitch(pose)
        j = np.empty((4, 4))
        for i in range(4):
            trial = held.copy()
            trial[i] += 0.1
            moved = self.model.link_poses(trial)[TCP_LINK]
            j[:, i] = (
                np.r_[moved[:3, 3] - pose[:3, 3], 0.07 * (self.radial_pitch(moved) - pitch)] / 0.1
            )
        # Limit command lead to prevent wind-up against an obstruction or load.
        lead = pose[:2, 3] - xyz[:2] - self.support_xy
        if np.linalg.norm(lead + xy_step) > 0.007 and lead @ xy_step > 0:
            xy_step = np.zeros(2)
        dz = np.clip(self.settled_z - xyz[2], -0.0006, 0.0006)
        z_goal = np.clip(
            pose[2, 3] + dz, self.commanded_hover_z - 0.007, self.commanded_hover_z + 0.007
        )
        dpitch = np.clip(np.deg2rad(7.3) - pitch, -np.deg2rad(1.2), np.deg2rad(1.2))
        wanted = np.r_[xy_step, z_goal - pose[2, 3], 0.07 * dpitch]
        dq = np.linalg.solve(j.T @ j + np.eye(4) * 1e-8, j.T @ wanted)
        cmd = held.copy()
        cmd[:4] = np.clip(held[:4] + limited(dq, 1.8), -100, 100)
        cmd[4] = np.clip(held[4] + roll, self.rise_roll - 8, self.rise_roll + 8)
        cmd[5] = max(30.0, held[5])
        commanded = self.model.tcp(cmd)
        if (
            abs(commanded[2] - self.commanded_hover_z) > 0.008
            or commanded[2] < pose[2, 3] - 0.0009
            or np.linalg.norm(commanded[:2] - self.hover_origin[:2]) > 0.175
        ):
            return self.stage_stop(q, "level target exceeded its travel bound")
        return cmd

    def stage_stop(self, q, reason):
        print(f"Cell 01 {self.phase}: {reason}", flush=True)
        if self.phase in ("descend", "grasp"):
            self.retract_xy = self.model.tcp(q)[:2].copy()
            self.enter("retract")
        elif self.phase in ("lift", "carry", "release"):
            self.enter("lost grasp")
            return self.hold(q)
        else:
            self.enter("hover stopped")
        cmd = q.copy()
        cmd[5] = max(q[5], min(30.0, q[5] + 1.0))
        return cmd

    def track_progress(self, error, minimum_gain, now):
        """Renew this stage's stall deadline only on a meaningful new best."""
        if self.progress_error - error >= minimum_gain:
            self.progress_error = error
            self.progress_time = now

    def stage_approach(self, q, policy, scene, wrist, now):
        if self.phase == "locate":
            block, bowl, _ = self.scene_measure(scene)
            if block is None or bowl is None:
                self.count = 0
                self.pickup_pixel = None
            else:
                if (
                    self.pickup_pixel is None
                    or np.linalg.norm(block - self.pickup_pixel) > 3
                    or self.bowl is None
                    or np.linalg.norm(bowl[:2] - self.bowl[:2]) > 3
                ):
                    self.count = 0
                self.pickup_pixel = block.copy()
                self.bowl = bowl.copy()
                if self.stable(True):
                    self.target_xy = self.cell_target(block)
                    self.enter("approach")
                else:
                    self.track_progress(3 - self.count, 1, now)
            return q.copy()

        pose = self.model.link_poses(q)[TCP_LINK]
        xyz = pose[:3, 3]
        z = xyz[2]
        if self.phase == "approach":
            # ACT supplies just the initial rise. The demonstrated rest TCP z is
            # about 39 mm. Freeze its supporting target once measured z reaches 55.
            goal = q + np.clip(policy - q, -8, 8)
            goal[5] = max(q[5], min(33.0, q[5] + 1.0))
            if z < 0.055:
                self.track_progress(0.055 - z, 0.001, now)
                if self.model.tcp(goal)[2] < z - 0.0003:
                    goal[:5] = q[:5]
                return goal
            held = q.copy() if self.stage_command is None else self.stage_command.copy()
            # Retain some load compensation without chasing the rest of ACT's
            # raised waypoint after switching control.
            held[:5] = q[:5] + np.clip(held[:5] - q[:5], -2.0, 2.0)
            held[5] = max(30.0, q[5])
            self.rise_z = z
            self.enter("height settle")
            self.height_samples.clear()
            return held
        if self.phase == "height settle":
            if z < HOVER or abs(z - self.rise_z) > 0.014:
                return self.stage_stop(q, "raised pose moved outside settling range")
            self.height_samples.append((now, z))
            self.height_samples = [(t, h) for t, h in self.height_samples if now - t <= 0.5]
            if now - self.height_samples[0][0] >= 0.25:
                self.track_progress(np.ptp([h for _, h in self.height_samples]), 0.0005, now)
            if (
                len(self.height_samples) >= 4
                and now - self.height_samples[0][0] >= 0.25
                and np.ptp([h for _, h in self.height_samples]) <= 0.002
            ):
                self.settled_z = z
                self.hover_origin = xyz.copy()
                nominal = self.model.tcp(self.stage_command)
                self.support_xy = nominal[:2] - xyz[:2]
                self.commanded_hover_z = nominal[2]
                self.rise_roll = self.stage_command[4]
                self.enter("overhead hover")
            return self.stage_command.copy()
        if (
            abs(z - self.settled_z) > 0.005
            or np.linalg.norm(xyz[:2] - self.hover_origin[:2]) > 0.170
        ):
            return self.stage_stop(q, "measured hover exceeded its travel bound")
        if self.phase == "overhead hover":
            # The target is the stationary cube localized before it was occluded.
            # Measure the follower's current XY with FK; the orange marker is on
            # the housing and is offset from the jaws as the shoulder turns.
            block, bowl, _ = self.scene_measure(scene)
            if (
                bowl is None
                or np.linalg.norm(self.bowl[:2] - bowl[:2]) > 6
                or (block is not None and np.linalg.norm(block - self.pickup_pixel) > 6)
            ):
                return self.stage_stop(q, "overhead reference changed")
            error = self.target_xy - xyz[:2]
            distance = np.linalg.norm(error)
            coarse = distance <= 0.014 and abs(
                self.radial_pitch(pose) - np.deg2rad(7.3)
            ) < np.deg2rad(5)
            if coarse:
                view, _ = self.hover_view(wrist)
                if self.stable(view is not None and view.tips is not None):
                    self.wrist_origin = xyz[:2].copy()
                    self.enter("wrist centering")
            else:
                self.count = 0
            # Renew only on net movement toward the cube. Oscillation around
            # a stationary pose must not keep the approach alive.
            self.track_progress(distance, 0.002, now)
            return self.cell_level_step(q, xyz, limited(error, 0.0018))

        view, _ = self.hover_view(wrist)
        if view is None or view.tips is None:
            return self.stage_stop(q, "wrist lost cube or finger landmarks")
        if np.linalg.norm(xyz[:2] - self.wrist_origin) > 0.030:
            return self.stage_stop(q, "wrist correction exceeded 30 mm")
        centered = self.wrist_centered(view, z) and abs(z - self.settled_z) < 0.002 and q[5] >= 25
        offset = np.abs(view.center - view.target(z))
        error = max(
            offset[0] / 13, offset[1] / 12, abs(view.angle) / 15, abs(z - self.settled_z) / 0.002
        )
        self.track_progress(error, 0.08, now)
        if centered:
            if self.count == 0:
                self.first_aligned = now
            if self.stable(True) and now - self.first_aligned >= 0.5:
                self.height = z
                self.enter("descend")
            return self.stage_command.copy()
        self.count = 0
        delta_xy = limited(self.wrist_translation(view, pose, z), 0.001)
        roll = float(np.clip(-view.angle * 0.10, -0.45, 0.45)) if view.full else 0.0
        return self.cell_level_step(q, xyz, delta_xy, roll)

    def step(self, q, policy, scene, wrist, stamps, now):
        if not self.cell01_staged:
            return self._step(q, policy, scene, wrist, stamps, now)
        if not np.isfinite(np.r_[q, policy, now]).all():
            raise ValueError("Non-finite joint state, policy or clock")
        # These windows limit time without measured progress, not stage duration.
        limits = {
            "locate": 3,
            "approach": 6,
            "height settle": 2,
            "overhead hover": 3,
            "wrist centering": 7,
            "descend": 10,
            "grasp": 3,
            "retract": 5,
            "lift": 8,
            "carry": 9,
            "release": 3,
        }
        held = q.copy() if self.stage_command is None else self.stage_command.copy()
        if self.phase not in limits:
            return held
        phase = self.phase
        if self.stage_clock != phase:
            self.stage_clock = phase
            self.progress_time = now
            self.progress_error = np.inf
        if self.stage_last_pair is None:
            self.stage_last_pair = now
        fresh = len(stamps) == 2 and all(0 <= now - t <= 0.20 for t in stamps)
        if not fresh or any(t <= old for t, old in zip(stamps, self.stage_stamps, strict=True)):
            if not fresh or now - self.stage_last_pair > 0.20:
                self.count = 0
                self.since = None
                self.height_samples.clear()
                # A descent target must not continue to drive down on camera loss.
                if self.phase in ("descend", "grasp") or now - self.stage_last_pair > 0.6:
                    cmd = self.stage_stop(q, "fresh paired camera frames unavailable")
                else:
                    cmd = held
            else:
                cmd = held
        else:
            if now - self.stage_last_pair > 0.20:
                self.count = 0
                self.since = None
                self.height_samples.clear()
                if self.phase in ("descend", "grasp"):
                    cmd = self.stage_stop(q, "gap in paired wrist observations")
                    self.stage_command = cmd.copy()
                    self.stage_stamps, self.stage_last_pair = tuple(stamps), now
                    return cmd
            self.stage_stamps, self.stage_last_pair = tuple(stamps), now
            if self.phase in (
                "locate",
                "approach",
                "height settle",
                "overhead hover",
                "wrist centering",
            ):
                cmd = self.stage_approach(q, policy, scene, wrist, now)
            else:
                cmd = self._step(q, policy, scene, wrist, stamps, now)
            if self.phase == phase and now - self.progress_time >= limits[phase]:
                cmd = self.stage_stop(q, f"no measured progress for {limits[phase]} s")
        self.stage_command = cmd.copy()
        return cmd

    def _step(self, q, policy, scene, wrist, stamps, now):
        if not np.isfinite(np.r_[q, policy]).all():
            raise ValueError("Non-finite joint state or policy action")
        if self.phase == "done":
            return policy
        fresh = all(0 <= now - t <= 0.20 for t in stamps)
        if (self.hover_only or self.align_hover) and self.hover_pose is not None:
            # Keep a fixed position target between camera frames. Repeatedly
            # commanding the measured position lets a loaded arm sag.
            z = self.model.tcp(q)[2]
            if self.align_hover and self.settled_z is not None and abs(z - self.settled_z) > 0.001:
                print(
                    f"Hover stopped: settled height changed {(z - self.settled_z) * 1000:.2f} mm",
                    flush=True,
                )
                self.enter("hover stopped")
                return q.copy()
            if self.outward and self.phase == "hover measure":
                self.max_step_dz = max(self.max_step_dz, abs(z - self.step_z))
                if self.max_step_dz > 0.001:
                    print(f"Outward test stopped: height changed {self.max_step_dz * 1000:.2f} mm")
                    self.enter("hover stopped")
                    return q.copy()
            if not fresh or abs(z - self.hover_z) > 0.003:
                print(
                    f"Hover stopped: fresh={fresh}, height change {(z - self.hover_z) * 1000:.1f} mm"
                )
                self.enter("hover stopped")
                return q.copy()
            if any(t <= old for t, old in zip(stamps, self.last_frame, strict=True)):
                return self.hover_pose.copy()
        if not fresh or any(t <= old for t, old in zip(stamps, self.last_frame, strict=True)):
            if not fresh:
                self.count = 0
                self.since = None
            if (
                fresh
                and self.hover_only
                and self.phase == "approach"
                and self.approach_command is not None
            ):
                return self.approach_command.copy()
            return self.hold(q)
        if any(t - old > 0.20 for t, old in zip(stamps, self.last_frame, strict=True)):
            self.count = 0
            if (self.hover_only or self.align_hover) and self.hover_pose is not None:
                self.height_samples.clear()
                self.errors.clear()
            else:
                self.since = None
        self.last_frame = stamps
        if self.phase == "locate":
            block, bowl, _ = overhead(scene)
            if block is None or bowl is None:
                self.count = 0
                return q.copy()
            target = TABLE_XY @ block + TABLE_ORIGIN
            if self.target_xy is None or np.linalg.norm(target - self.target_xy) > 0.005:
                self.count = 0
            self.target_xy, self.bowl = target, bowl
            self.pickup_pixel = block.copy()
            if self.stable(True):
                self.enter("approach")
            return q.copy()

        pose = self.model.link_poses(q)[TCP_LINK]
        xyz = pose[:3, 3]
        z = xyz[2]
        if self.cell01_staged:
            # The close-up detector needs a larger projected cube. Transfer
            # only with a fresh full detection, then keep the strict detector.
            if self.phase == "descend" and not self.stage_contact and z > 0.010:
                view, bowl_seen = self.hover_view(wrist)
            else:
                view, bowl_seen = self.contact_view(wrist)
                if self.phase == "descend" and not self.stage_contact:
                    if self.wrist_centered(view, z):
                        self.stage_contact = True
                    elif z > 0.001:
                        view, bowl_seen = self.hover_view(wrist)
                    else:
                        return self.stage_stop(q, "near-contact wrist landmarks unavailable")
        else:
            view, bowl_seen = wrist_view(wrist)
        if self.phase == "approach":
            # Handoff uses visibility, not the distance from an overhead estimate.
            wrist_ready = view is not None
            if self.align_hover and wrist_ready:
                offset = self.overhead_offset(scene)
                wrist_ready = (
                    view.tips is not None and offset is not None and np.linalg.norm(offset) <= 45
                )
            if z >= HOVER and self.stable(wrist_ready):
                self.wrist_acquired = True
                self.height = z
                self.enter("align")
        if self.phase == "approach":
            # ACT chooses the approach path. Stop short of the final descent.
            # Near rest the tip starts below HOVER, so allow travel upwards.
            goal = q + np.clip(policy - q, -8, 8)
            goal[5] = max(25, goal[5])
            goal_z = self.model.tcp(goal)[2]
            self.left_rest |= z >= HOVER + 0.025
            outside_pickup = (
                min(
                    np.linalg.norm(xyz[:2] - self.target_xy),
                    np.linalg.norm(self.model.tcp(goal)[:2] - self.target_xy),
                )
                > 0.090
            )
            brake = (
                (self.hover_only or self.align_hover)
                and not outside_pickup
                and self.approach_command is not None
            )
            if brake:
                # Ramp absolute targets to preserve the supporting motor load.
                prior = self.approach_command
                goal = prior + np.clip(goal - prior, -0.8, 0.8)
                goal_z = self.model.tcp(goal)[2]
            if (not brake or min(z, goal_z) > HOVER + 0.012) and (
                goal_z >= HOVER
                and (not self.left_rest or z > HOVER + 0.010)
                or not self.left_rest
                and outside_pickup
            ):
                self.approach_command = goal.copy()
                return goal
            self.height = HOVER
            self.enter("align")

        if self.hover_only or (
            self.align_hover
            and self.phase in ("align", "height settle", "overhead hover", "wrist centering")
        ):
            if self.hover_pose is None:
                self.hover_pose = (
                    q if self.approach_command is None else self.approach_command
                ).copy()
                self.hover_z = z
                self.commanded_hover_z = self.model.tcp(self.hover_pose)[2]
                self.enter("height settle")
                self.since = now
                self.last_adjust = now
                self.hover_origin = xyz.copy()
            if self.phase == "height settle":
                if now - self.since > 2:
                    print("Hover stopped: height did not settle", flush=True)
                    self.enter("hover stopped")
                    return q.copy()
                self.height_samples.append((now, z))
                self.height_samples = [(t, h) for t, h in self.height_samples if t >= now - 0.65]
                if (
                    len(self.height_samples) >= 8
                    and now - self.height_samples[0][0] >= 0.50
                    and np.ptp([h for _, h in self.height_samples]) <= 0.001
                ):
                    self.settled_z = z
                    self.enter("overhead hover")
                    self.since = self.last_adjust = now
                return self.hover_pose.copy()
            if self.phase == "overhead hover":
                offset = self.overhead_offset(scene) if self.align_hover else None
                if self.align_hover:
                    # The orange marker is on the housing. Use its proximity
                    # for handoff; only the wrist can judge pad alignment.
                    ready = (
                        view is not None
                        and view.tips is not None
                        and (
                            self.wrist_acquired
                            or (offset is not None and np.linalg.norm(offset) <= 45)
                        )
                    )
                else:
                    ready = view is not None and view.tips is not None and view.full
                if not self.align_hover and view is not None:
                    self.wrist_acquired = True
                if self.stable(ready):
                    self.wrist_acquired = True
                    self.enter("wrist centering" if self.align_hover else "hover settle")
                    self.since = now
                else:
                    if (
                        now - self.since > (8 if self.align_hover else 4)
                        or np.linalg.norm(xyz[:2] - self.hover_origin[:2]) > 0.025
                    ):
                        print("Overhead hover ended before wrist acquisition", flush=True)
                        self.enter("hover stopped")
                        return q.copy()
                    if now - self.last_adjust >= 0.20:
                        nominal = self.model.tcp(self.hover_pose)
                        if self.align_hover:
                            delta = (
                                limited(TABLE_XY @ offset, 0.001)
                                if offset is not None and not (ready or self.wrist_acquired)
                                else np.zeros(2)
                            )
                        elif self.wrist_acquired:
                            if view is None or view.tips is None:
                                return self.hover_pose.copy()
                            delta = self.wrist_translation(view, pose, z)
                        else:
                            delta = limited(self.target_xy - nominal[:2], 0.002)
                        # Preserve the loaded joint target. The measured tip can sit
                        # below the nominal tip even during a stable hold.
                        self.hover_pose = self.level_hover_step(delta, z)
                        self.last_adjust = now
                    return self.hover_pose.copy()
            if view is None or view.tips is None or (not self.align_hover and not view.full):
                print("Hover stopped: block or pads not fully visible")
                self.enter("hover stopped")
                return q.copy()
            if self.phase == "wrist centering":
                error = view.center - view.target(z)
                aligned = (
                    view.full
                    and abs(error[0]) <= 13
                    and abs(error[1]) <= 12
                    and abs(view.angle) <= 15
                    and q[5] >= 25
                    and abs(z - self.settled_z) <= 0.00035
                )
                if aligned:
                    if self.count == 0:
                        self.first_aligned = now
                    if self.stable(True) and now - self.first_aligned >= 0.5:
                        print(
                            f"Aligned hover: offset {error.round(1)} px, angle {view.angle:.1f} deg, "
                            f"height change {(z - self.settled_z) * 1000:.2f} mm",
                            flush=True,
                        )
                        if self.hover_only:
                            self.enter("hover complete")
                        else:
                            self.height = self.settled_z
                            self.hover_pose = self.approach_command = None
                            self.settled_z = None
                            self.height_samples.clear()
                            self.enter("descend")
                            return q.copy()
                else:
                    self.count = 0
                    if (
                        now - self.since > 8
                        or np.linalg.norm(xyz[:2] - self.hover_origin[:2]) > 0.025
                    ):
                        self.enter("hover stopped")
                        return self.hover_pose.copy()
                    if now - self.last_adjust >= 0.20:
                        xy = self.wrist_translation(view, pose, z)
                        roll = float(np.clip(-view.angle * 0.25, -1.0, 1.0)) if view.full else 0.0
                        self.hover_pose = self.level_hover_step(xy, z, roll)
                        self.last_adjust = now
                return self.hover_pose.copy()
            error = view.center - view.tips.mean(axis=0)
            self.errors.append(float(error[0] if self.outward else np.linalg.norm(error)))
            if self.phase == "hover measure":
                self.max_step_dz = max(self.max_step_dz, abs(z - self.step_z))
            if now - self.since >= 0.65 and len(self.errors) >= 8:
                distance = float(np.median(self.errors[-3:]))
                if self.phase == "hover settle":
                    self.before = distance
                    self.jitter = float(np.ptp(self.errors))
                    self.step_z = z
                    self.max_step_dz = 0.0
                    print(
                        f"Pre-step jitter {self.jitter:.2f} px across {len(self.errors)} frames",
                        flush=True,
                    )
                    if self.outward:
                        target = self.outward_target(self.hover_pose)
                        if target is None or distance <= self.jitter:
                            print("Outward test stopped: no valid step or rightward offset")
                            self.enter("hover stopped")
                            return self.hover_pose.copy()
                        self.hover_pose = target
                    else:
                        # Pan rotates around the vertical base axis. Keep every
                        # load-bearing joint at its captured absolute target.
                        target = self.hover_pose.copy()
                        target[0] += 0.75
                        optical = pose[:3, :3] @ OPTICAL_AXES
                        travel = self.model.tcp(target) - self.model.tcp(self.hover_pose)
                        projection = optical.T @ travel
                        if abs(float(error @ projection)) < 1e-6:
                            self.enter("hover stopped")
                            return q.copy()
                        self.hover_pose[0] += float(np.sign(error @ projection)) * 0.75
                    self.enter("hover measure")
                    self.since = now
                    self.errors.clear()
                else:
                    print(
                        f"Hover error {self.before:.1f} -> {distance:.1f} px; "
                        f"peak step height change {self.max_step_dz * 1000:.2f} mm",
                        flush=True,
                    )
                    self.enter("hover complete")
            return self.hover_pose.copy()
        if self.phase == "retract":
            if self.cell01_staged:
                self.track_progress(max(0.0, HOVER - z) + 0.001 * max(0.0, 25 - q[5]), 0.001, now)
            cmd = self.move_tip(q, np.r_[self.retract_xy - xyz[:2], np.clip(HOVER - z, 0, 0.0015)])
            cmd[5] = np.clip(30.0, q[5] - 1, q[5] + 1)
            if z >= HOVER - 0.002:
                self.height = HOVER
                if self.cell01_staged:
                    if q[5] >= 25:
                        self.enter("empty grasp")
                elif self.relocate_after_retract:
                    self.relocate_after_retract = False
                    if self.failed_grasps > 1:
                        self.enter("empty grasp")
                        return cmd
                    self.wrist_acquired = False
                    self.target_xy = self.pickup_pixel = None
                    self.hover_pose = self.approach_command = self.settled_z = None
                    self.height_samples.clear()
                    self.enter("reacquire")
                    self.retry_hold = cmd.copy()
                else:
                    self.enter("align")
            return cmd

        if self.phase == "reacquire":
            self.retry_hold[5] = np.clip(30.0, q[5] - 1, q[5] + 1)
            block, bowl, _ = overhead(scene)
            if (
                q[5] < 25
                or block is None
                or bowl is None
                or np.linalg.norm(bowl[:2] - self.bowl[:2]) >= 6
            ):
                self.count = 0
                self.pickup_pixel = None
            else:
                if self.pickup_pixel is None or np.linalg.norm(block - self.pickup_pixel) > 3:
                    self.count = 0
                self.pickup_pixel = block.copy()
                if self.stable(True):
                    self.target_xy = TABLE_XY @ block + TABLE_ORIGIN
                    self.bowl = bowl
                    self.approach_command = self.retry_hold.copy()
                    self.enter("align")
            return self.retry_hold.copy()

        if self.phase in ("align", "descend"):
            if view is not None:
                self.wrist_acquired = True
            roll = 0.0
            aligned = False
            if not self.wrist_acquired:
                delta_xy = (
                    limited(self.target_xy - xyz[:2], 0.002) if z >= HOVER - 0.003 else np.zeros(2)
                )
                self.height = HOVER
            elif view is None or view.tips is None:
                if self.phase == "align":
                    return self.hold(q)
                delta_xy = np.zeros(2)
            else:
                delta_xy = self.wrist_translation(view, pose, z)
                roll = float(np.clip(-view.angle * 0.25, -1.0, 1.0)) if view.full else 0.0
                aligned = self.wrist_centered(view, z)
            if self.phase == "descend" and not aligned:
                if self.cell01_staged:
                    return self.stage_stop(q, "wrist lost centered block during descent")
                if z <= GRASP_HEIGHT + 0.001:
                    self.retry_pickup(xyz[:2])
                else:
                    self.retract_xy = xyz[:2].copy()
                    self.enter("retract")
                return q.copy()
            if self.phase == "align" and self.stable(aligned and abs(z - self.height) < 0.003):
                self.enter("descend")
            if self.phase == "descend":
                if self.cell01_staged:
                    self.track_progress(max(0.0, z - GRASP_HEIGHT), 0.001, now)
                if z <= GRASP_HEIGHT + 0.001:
                    if not view.around_block():
                        if self.cell01_staged:
                            return self.stage_stop(q, "jaws do not straddle the block")
                        self.retry_pickup(xyz[:2])
                        return q.copy()
                    if self.count == 0:
                        # Preserve the last supporting joint targets while the
                        # fingers close, including compensation for arm load.
                        self.release_pose = (
                            q if self.descent_command is None else self.descent_command
                        ).copy()
                    if self.stable(True):
                        self.close_target = q[5]
                        self.enter("grasp")
                    return self.release_pose.copy()
                self.count = 0
                # Approach the closure plane, then wait there for evidence.
                # Never keep lowering past it to make a one-sided grasp fit.
                self.height = max(GRASP_HEIGHT, self.height - 0.00065)
            dz = np.clip(self.height - z, -0.0008, 0.0015)
            cmd = self.move_tip(q, np.r_[delta_xy, dz], roll)
            cmd[5] = np.clip(30.0, q[5] - 1, q[5] + 1)
            if self.phase == "descend":
                self.descent_command = cmd.copy()
            return cmd

        if self.phase == "grasp":
            # Hold the contact pose while pressure builds.
            cmd = self.release_pose.copy()
            if self.grasp_started is None:
                self.grasp_started = now
            if self.cell01_staged:
                self.track_progress(q[5], 0.5, now)
            elif now - self.grasp_started >= 3.0:
                self.retry_pickup(xyz[:2])
                return q.copy()
            straddled = view is not None and view.full and view.around_block()
            if self.cell01_staged and not straddled:
                return self.stage_stop(q, "lost between-fingers evidence at grasp")
            if self.close_target > 20 and not straddled:
                self.retry_pickup(xyz[:2])
                return q.copy()
            self.close_target = max(11.0, self.close_target - 0.8)
            cmd[5] = self.close_target
            if self.grasp_confirmed(q[5], view, now):
                self.lift_xy = xyz[:2].copy()
                self.enter("lift")
            elif self.close_target <= 12 and q[5] < 15:
                if self.cell01_staged:
                    return self.stage_stop(q, "empty jaw closure")
                self.retry_pickup(xyz[:2])
                return q.copy()
            return cmd

        if self.phase in ("lift", "carry", "release"):
            _, bowl, gripper = overhead(scene)
        if self.phase in ("lift", "carry"):
            if not 16.5 <= q[5] <= 22:
                self.enter("lost grasp")
                return self.hold(q)
            if self.phase == "lift":
                if self.cell01_staged:
                    self.track_progress(max(0.0, CARRY_HEIGHT - z), 0.001, now)
                held_at_height = (
                    z >= CARRY_HEIGHT - 0.004
                    and view is not None
                    and view.full
                    and view.around_block()
                    and q[5] - self.close_target >= 3
                )
                if self.stable(held_at_height):
                    self.enter("carry")
            if self.phase == "lift":
                delta_xy = self.lift_xy - xyz[:2]
            elif gripper is None or bowl is None:
                self.count = 0
                return self.hold(q)
            else:
                if np.linalg.norm(self.bowl[:2] - bowl[:2]) >= 6:
                    self.count = 0
                    return self.hold(q)
                self.bowl = bowl
                offset = self.bowl[:2] - gripper
                if self.cell01_staged:
                    self.track_progress(np.linalg.norm(offset), 2.0, now)
                if self.stable(np.linalg.norm(offset) < self.bowl[2] * 0.44 and bowl_seen):
                    self.release_pose = q.copy()
                    self.enter("release")
                    cmd = q.copy()
                    cmd[5] = self.close_target
                    return cmd
                delta_xy = TABLE_XY @ offset
            cmd = self.move_tip(
                q, np.r_[limited(delta_xy, 0.0025), np.clip(CARRY_HEIGHT - z, -0.001, 0.0025)]
            )
            cmd[5] = self.close_target
            return cmd
        if self.phase == "release":
            if (
                not bowl_seen
                or bowl is None
                or gripper is None
                or np.linalg.norm(bowl[:2] - gripper) >= bowl[2] * 0.44
            ):
                self.count = 0
                return q.copy()
            cmd = self.release_pose.copy()
            cmd[5] = min(32.0, q[5] + 2)
            if self.cell01_staged:
                self.track_progress(max(0.0, 29 - q[5]), 0.5, now)
            if self.stable(q[5] >= 29):
                self.enter("done")
            return cmd
        return self.hold(q)

    def hold(self, q):
        if self.phase == "reacquire":
            return self.retry_hold.copy()
        cmd = self.release_pose.copy() if self.phase == "grasp" else q.copy()
        if self.phase in ("grasp", "lift", "carry", "lost grasp"):
            cmd[5] = self.close_target
        return cmd
