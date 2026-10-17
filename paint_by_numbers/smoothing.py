"""Edge-preserving smoothing applied before colour quantisation.

Mean-shift filtering flattens texture, sensor noise and JPEG block artefacts
into locally constant patches while leaving strong edges (object outlines,
the horizon, a jawline) in place. Quantising the smoothed image instead of the
raw one is what stops the palette boundaries from following noise.
"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def auto_spatial_radius(image: np.ndarray, work_width: int = 1400) -> int:
    """Mean-shift spatial radius: ~1% of the working width, at least 5 px."""
    w = image.shape[1]
    if work_width and w > work_width:
        w = work_width
    return max(5, int(round(w / 100)))


def mean_shift_smooth(
    image: np.ndarray, spatial_radius: int, color_radius: float, work_width: int = 1400,
) -> np.ndarray:
    """Mean-shift filter *image*.

    Mean shift costs roughly pixels x spatial_radius^2, so large images are
    filtered at a reduced working width and the flat result is upsampled
    bilinearly. Flat patches survive upsampling with no visible change, and
    the cost stays bounded regardless of input size.

    Parameters
    ----------
    image          : (H, W, 3) uint8 RGB
    spatial_radius : window radius in pixels at the working resolution
    color_radius   : colour window radius in 0-255 units; pixels further apart
                     than this are treated as different surfaces. 0 disables.
    work_width     : filter at this width when the image is wider; 0 = full res

    Returns
    -------
    (H, W, 3) uint8 RGB
    """
    if color_radius <= 0:
        return image
    h, w = image.shape[:2]
    bgr = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2BGR)

    if work_width and w > work_width:
        scale = work_width / w
        small = cv2.resize(bgr, (work_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        logger.info("Smoothing at working width %d px (%.2fx)", work_width, scale)
        out = cv2.pyrMeanShiftFiltering(small, sp=float(spatial_radius), sr=float(color_radius), maxLevel=1)
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        out = cv2.pyrMeanShiftFiltering(bgr, sp=float(spatial_radius), sr=float(color_radius), maxLevel=1)

    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
