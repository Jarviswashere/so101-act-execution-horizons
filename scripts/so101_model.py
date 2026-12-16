"""SO-101 3D model for the ghost arm preview: joint units to angles, forward kinematics, meshes.

Model: assets/so101/so101_new_calib.urdf from TheRobotStudio/SO-ARM100 (Apache-2.0, see
assets/so101/SOURCE.md). In that model every joint's zero is the middle of its range, the same
zero LeRobot uses for its degrees mode. LeRobot's own kinematics feeds its degree readings straight
into this URDF, so we do the same.

Units: our datasets and policies use use_degrees=false. Body joints are -100..100 across the
calibrated range (range_min..range_max in ticks), the gripper is 0..100. LeRobot's degrees mode is
    deg = (ticks - (range_min + range_max) / 2) * 360 / 4095
and ticks = range_min + (norm + 100) / 200 * (range_max - range_min), so for a body joint
    deg = norm / 100 * (range_max - range_min) / 2 * 360 / 4095.
The gripper is drawn by spreading 0..100 over the URDF gripper limits. The SO-ARM100 README says
the gripper mapping is not in the URDF yet, so the jaw opening in 3D is only a picture; the close
point uses the gripper value itself, not the drawn angle.
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ARM_DIR = Path(__file__).resolve().parent.parent
URDF_PATH = ARM_DIR / "assets" / "so101" / "so101_new_calib.urdf"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TICKS_PER_TURN = 4095  # STS3215 resolution minus 1, as in LeRobot's degrees mode
TCP_LINK = "gripper_frame_link"  # point between the jaw tips, from the URDF


def calibration_path(robot_id: str | None = None) -> Path:
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

    rid = robot_id or os.environ.get("FOLLOWER_ID", "follower_a")
    return Path(HF_LEROBOT_CALIBRATION) / "robots" / "so_follower" / f"{rid}.json"


def load_calibration(path: Path | None = None) -> dict[str, dict]:
    return json.loads((path or calibration_path()).read_text())


def _rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _origin(el: ET.Element | None) -> np.ndarray:
    t = np.eye(4)
    if el is not None:
        t[:3, :3] = _rpy_matrix(*[float(v) for v in el.get("rpy", "0 0 0").split()])
        t[:3, 3] = [float(v) for v in el.get("xyz", "0 0 0").split()]
    return t


def _axis_angle(axis: np.ndarray, a: float) -> np.ndarray:
    x, y, z = axis / np.linalg.norm(axis)
    c, s, C = np.cos(a), np.sin(a), 1 - np.cos(a)
    t = np.eye(4)
    t[:3, :3] = [
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ]
    return t


@dataclass
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


@dataclass
class Visual:
    mesh: Path
    origin: np.ndarray
    rgba: tuple[float, float, float, float]


@dataclass
class SO101Model:
    calibration: dict[str, dict]
    joints: list[Joint] = field(default_factory=list)  # parent before child
    visuals: dict[str, list[Visual]] = field(default_factory=dict)
    root: str = ""

    @classmethod
    def load(cls, calibration: dict[str, dict], urdf: Path = URDF_PATH) -> SO101Model:
        tree = ET.parse(urdf).getroot()
        colors = {}
        for m in tree.findall("material"):
            c = m.find("color")
            if c is not None:
                colors[m.get("name")] = tuple(float(v) for v in c.get("rgba").split())
        model = cls(calibration)
        for link in tree.findall("link"):
            vis = []
            for v in link.findall("visual"):
                mesh = v.find("geometry/mesh")
                if mesh is None:
                    continue
                mat = v.find("material")
                rgba = colors.get(mat.get("name") if mat is not None else "", (0.7, 0.7, 0.7, 1.0))
                vis.append(
                    Visual(urdf.parent / mesh.get("filename"), _origin(v.find("origin")), rgba)
                )
            model.visuals[link.get("name")] = vis
        joints = {}
        for j in tree.findall("joint"):
            lim = j.find("limit")
            ax = j.find("axis")
            joints[j.get("child") or j.find("child").get("link")] = Joint(
                name=j.get("name"),
                kind=j.get("type"),
                parent=j.find("parent").get("link"),
                child=j.find("child").get("link"),
                origin=_origin(j.find("origin")),
                axis=np.array(
                    [float(v) for v in (ax.get("xyz") if ax is not None else "0 0 1").split()]
                ),
                lower=float(lim.get("lower")) if lim is not None else 0.0,
                upper=float(lim.get("upper")) if lim is not None else 0.0,
            )
        children = set(joints)
        model.root = next(n for n in model.visuals if n not in children)
        # order joints so a parent link's pose is known before its child's
        done, ordered = {model.root}, []
        while len(ordered) < len(joints):
            for child, j in joints.items():
                if child not in done and j.parent in done:
                    ordered.append(j)
                    done.add(child)
        model.joints = ordered
        return model

    def norm_to_rad(self, norm: np.ndarray) -> dict[str, float]:
        """6 values in dataset units (use_degrees=false) to URDF joint angles in radians."""
        out = {}
        for name, v in zip(JOINTS, norm, strict=True):
            c = self.calibration[name]
            if name == "gripper":
                j = next(j for j in self.joints if j.name == "gripper")
                out[name] = j.lower + float(np.clip(v, 0, 100)) / 100 * (j.upper - j.lower)
            else:
                span = c["range_max"] - c["range_min"]
                out[name] = float(np.deg2rad(v / 100 * span / 2 * 360 / TICKS_PER_TURN))
        return out

    def link_poses(self, norm: np.ndarray) -> dict[str, np.ndarray]:
        """World (robot base) pose of every link, 4x4, for one 6-joint state in dataset units."""
        q = self.norm_to_rad(norm)
        poses = {self.root: np.eye(4)}
        for j in self.joints:
            t = poses[j.parent] @ j.origin
            if j.kind in ("revolute", "continuous"):
                t = t @ _axis_angle(j.axis, q.get(j.name, 0.0))
            poses[j.child] = t
        return poses

    def tcp(self, norm: np.ndarray) -> np.ndarray:
        """Point between the jaw tips, in metres, robot base frame."""
        return self.link_poses(norm)[TCP_LINK][:3, 3]

    def tcp_path(self, states: np.ndarray) -> np.ndarray:
        return np.array([self.tcp(s) for s in states])


def load_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Binary STL to (vertices N x 3, vertex normals N x 3), three vertices per triangle."""
    data = path.read_bytes()
    n = int(np.frombuffer(data, np.uint32, 1, 80)[0])
    rec = np.frombuffer(
        data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84
    )
    verts = rec["v"].reshape(-1, 3).astype(np.float32)
    normals = np.repeat(rec["n"], 3, axis=0).astype(np.float32)
    return verts, normals


def close_steps(
    gripper: np.ndarray, open_min: float = 20.0, drop: float = 10.0, closed_max: float = 18.0
) -> list[int]:
    """Every index where the gripper goes from open (>= open_min) to closing: at least `drop`
    below the open peak and at or below closed_max.

    Demos open to 21 to 36. Some close the target to 0; others only to 13 to 17 (the leader was
    not squeezed fully; the block holds the follower at 16 to 18 either way). After the drop the
    gripper often closes again over the bowl, so there can be more than one.
    """
    out, peak = [], None
    for i, g in enumerate(gripper):
        if g >= open_min:
            peak = g if peak is None else max(peak, g)
        elif peak is not None and g <= min(closed_max, peak - drop):
            out.append(i)
            peak = None
    return out


def close_step(gripper: np.ndarray) -> int | None:
    """The first close (the grab in a demo)."""
    steps = close_steps(gripper)
    return steps[0] if steps else None
