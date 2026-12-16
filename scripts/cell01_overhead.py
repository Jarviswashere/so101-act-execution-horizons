"""Overhead measurements for the fixed cell 01 block-and-bowl setup.

Input is native RGB. Pixel coordinates refer to the 480 x 360 overhead view
used by block_to_bowl_guidance. Robot-frame XY is in metres.
"""

import numpy as np
from block_to_bowl_guidance import TABLE_XY, overhead

# Starts of episodes 12--18 and 87 and the matched physical trial span x=157..165,
# y=125..128. The nearest other placement in the 90 demos is about 20 px away.
CELL_CENTER = np.array([160.5, 126.5])
CELL_RADIUS = 10.0

# At the median successful start pixel, predict the local gripper XY from the
# eight measured closure poses. Keep the original 125-demo fit for the small
# variations in block pixel within this cell. Wrist vision refines this estimate.
REFERENCE_PIXEL = np.array([163.99, 126.19])
REFERENCE_XY = np.array([0.195745, -0.114993])


def in_cell01(block_xy):
    if block_xy is None:
        return False
    xy = np.asarray(block_xy, dtype=float)
    return xy.shape == (2,) and np.linalg.norm(xy - CELL_CENTER) <= CELL_RADIUS


def measure(scene_rgb):
    """Return a visible cell 01 block, bowl and gripper housing marker, or None per item.

    The block often becomes occluded during the approach. The housing marker
    is only a coarse location: it does not identify the finger pads.
    """
    block, bowl, marker = overhead(scene_rgb)
    return block if in_cell01(block) else None, bowl, marker


def table_target(block_xy):
    """Coarse robot-frame XY for a visible cell 01 placement."""
    if not in_cell01(block_xy):
        raise ValueError("Cell 01 table target requires a confirmed cell 01 block")
    return REFERENCE_XY + TABLE_XY @ (np.asarray(block_xy) - REFERENCE_PIXEL)
