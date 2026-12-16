"""Cell 01 wrist landmarks, in a 480×270 view of the raw camera RGB image."""

from dataclasses import dataclass

import cv2
import numpy as np
from block_to_bowl_guidance import wrist_view as _ordinary_wrist_view


@dataclass
class WristMeasurement:
    upper_edge_y: float
    offset_px: float  # Positive when the block lies toward the lower finger.
    aligned: bool
    center_xy: tuple[float, float] | None
    tip_mid_xy: tuple[float, float]
    upper_tip_xy: tuple[float, float]
    size_xy: tuple[int, int]
    angle: float


def measure_wrist(rgb: np.ndarray) -> WristMeasurement | None:
    im = cv2.resize(rgb, (480, 270), interpolation=cv2.INTER_AREA)
    r, g, b = cv2.split(im.astype(np.float32))
    # The white cube has a warm tint. Opening the mask removes the thin mat lines.
    white = (
        (r > 100) & (g > 65) & (b > 54) & (r > 1.075 * g) & (g > 0.47 * r) & (b > 0.32 * r)
    ).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    candidates = []
    for idx in range(1, count):
        x, y, width, height, area = stats[idx]
        if not (
            65 < x < 228
            and x + width >= 231
            and 36 <= width <= 195
            and 10 <= height <= 176
            and area >= 420
            and y >= 75
        ):
            continue
        # Require a broad continuous patch on the same vertical probe used to
        # compare the live miss with episodes 12–18 and 87.
        occupied = np.sum(labels[:, 224:231] == idx, axis=1) >= 5
        runs = np.convolve(occupied, np.ones(8, dtype=int), mode="valid")
        edges = np.flatnonzero(runs == 8)
        if edges.size:
            candidates.append((idx, float(edges[0]), x, y, width, height, area))
    if len(candidates) != 1:
        return None
    idx, edge, x, y, width, height, area = candidates[0]

    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_RGB2HSV))
    orange = (h < 20) & (s > 189) & (v > 75)
    # The upper tip is rigid relative to the camera. Measure it in each frame.
    ys, xs = np.where(orange[65:144, 155:230])
    if len(xs) < 80:
        return None
    edge_x = np.percentile(xs, 98)
    upper_x = float(edge_x + 155)
    upper_y = float(np.median(ys[xs >= edge_x - 2]) + 65)
    if not (198 <= upper_x <= 224 and 94 <= upper_y <= 125):
        return None

    # The lower tip can run outside the image at demonstration openings.
    # Use the directly visible inner face of the lower jaw closer to its base.
    lower_rows = []
    for col in range(80, 104, 3):
        indices = np.flatnonzero(orange[175:, col])
        if len(indices) >= 6:
            lower_rows.append(indices[0] + 175)
    if len(lower_rows) < 5:
        return None
    lower_inner_y = float(np.median(lower_rows))
    if lower_inner_y <= upper_y + 44:
        return None
    mid = (upper_x, (upper_y + lower_inner_y) * 0.5)

    # Clipped slivers provide a direction but no reliable centroid. Only
    # substantial, compact detections clear of the image boundary can close.
    substantial = (
        x + width < 479
        and y + height < 269
        and width >= 65
        and height >= 75
        and area >= 4500
        and area >= 0.5 * width * height
        and 0.52 <= width / height <= 1.75
    )
    center = (float(x + width / 2), float(y + height / 2)) if substantial else None
    aligned = (
        substantial
        and 104 <= edge <= 156
        and abs(center[0] - upper_x) <= 36
        and upper_y + 15 <= center[1] <= lower_inner_y - 9
    )
    ys, xs = np.where(labels == idx)
    _, _, angle = cv2.minAreaRect(np.column_stack((xs, ys)).astype(np.float32))
    angle = float((angle + 45) % 90 - 45)
    return WristMeasurement(
        edge, edge - 138.5, bool(aligned), center, mid, (upper_x, upper_y), (width, height), angle
    )


class Cell01WristView:
    """Controller coordinates use the 320×180 wrist convention.

    With a clipped sliver only the edge's vertical displacement is usable.
    The partial view's center is an error proxy and cannot authorize closure.
    """

    def __init__(self, m):
        self.measurement = m
        scale = 2.0 / 3.0
        mid = np.asarray(m.tip_mid_xy) * scale
        upper = np.asarray(m.upper_tip_xy) * scale
        self.tips = np.stack([upper, 2 * mid - upper])
        self.size = np.asarray(m.size_xy) * scale
        self.angle = m.angle
        self.full = m.center_xy is not None
        self.center = (
            np.asarray(m.center_xy) * scale
            if self.full
            else mid + np.array([0.0, m.offset_px * scale])
        )

    def target(self, height):
        mid = self.tips.mean(axis=0)
        if not self.full:
            return mid
        x = mid[0] + np.interp(height, [-0.025, 0, 0.04], [-5, 10, 29])
        # At contact use the upper-edge position demonstrated in cell 01;
        # at hover, use the complete block centre and the visible jaw gap.
        t = np.clip((height + 0.014) / 0.054, 0.0, 1.0)
        contact_y = self.center[1] - self.measurement.offset_px * (2.0 / 3.0)
        return np.array([x, (1 - t) * contact_y + t * mid[1]])

    def around_block(self):
        return self.full and self.measurement.aligned


def cell01_wrist_view(rgb):
    _, bowl_seen = _ordinary_wrist_view(rgb)
    measured = measure_wrist(rgb)
    return (Cell01WristView(measured) if measured is not None else None), bowl_seen


class Cell01HoverView:
    """Whole-cube acquisition above the grasp. The lower jaw is often clipped."""

    def __init__(self, cube, upper, lower):
        self.center = cube.center
        self.size = cube.size
        self.angle = cube.angle
        self.full = True
        # These are the upper tip and visible lower jaw, not two measured tips.
        self.tips = np.array([upper, lower])

    def target(self, height):
        # Approximate cube projection relative to the fixed upper pad in cell
        # 01 frames with TCP XY near the successful grasp, in 320x180 pixels.
        dx = np.interp(height, [0.0, 0.010, 0.020, 0.040], [0.0, 10.0, 13.0, 19.0])
        dy = np.interp(height, [0.0, 0.010, 0.020, 0.040], [66.0, 64.0, 60.0, 54.0])
        return self.tips[0] + [dx, dy]

    def around_block(self):
        return False


def cell01_hover_view(rgb):
    """Return a full, distinct wrist cube for approach/descent steering only."""
    cube, bowl_seen = _ordinary_wrist_view(rgb)
    if cube is None or not cube.full or min(cube.size) < 22 or max(cube.size) > 110:
        return None, bowl_seen
    im = cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA)
    x, y = np.rint(cube.center).astype(int)
    r, g, b = np.median(im[y - 4 : y + 5, x - 4 : x + 5], axis=(0, 1))
    if not (r >= 160 and min(g, b) > 105 and r >= 0.94 * max(g, b)):
        return None, bowl_seen
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_RGB2HSV))
    orange = (h < 20) & (s > 189) & (v > 75)
    ys, xs = np.where(orange[45:96, 104:154])
    if len(xs) < 40:
        return None, bowl_seen
    end = np.percentile(xs, 98)
    upper = np.array([104 + end, 45 + np.median(ys[xs >= end - 2])])
    if not (132 <= upper[0] <= 149 and 62 <= upper[1] <= 84):
        return None, bowl_seen
    # The lower pad can be outside the image at a wide opening. Confirm jaw
    # presence at its base and register targets to the visible upper tip.
    lower_y, lower_x = np.where(orange[126:, 45:70])
    if len(lower_x) < 50:
        return None, bowl_seen
    lower = [45 + np.median(lower_x), 126 + np.percentile(lower_y, 10)]
    return Cell01HoverView(cube, upper, lower), bowl_seen
