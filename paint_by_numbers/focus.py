"""Focus region: boxes around the subject whose pixels count more in the palette fit.

A face covers few pixels, so an unweighted palette spends most of its paints on
the background. Inside the boxes every pixel counts *weight* times when the
palette is chosen, which moves paints to the subject. Nothing else changes: the
colour count, the smoothing and the minimum region sizes are the same everywhere.
"""

import hashlib

import numpy as np


def parse_focus_box(text: str, width: int, height: int) -> tuple:
    """Parse 'X0,Y0,X1,Y1' (left, top, right, bottom) into a pixel box.

    Values are fractions of the image size when all are at most 1, otherwise
    pixels. The box is clipped to the image. Raises ValueError if it is malformed
    or empty.
    """
    x0, y0, x1, y1 = (float(v) for v in text.split(","))
    if max(x0, y0, x1, y1) <= 1:
        x0, y0, x1, y1 = x0 * width, y0 * height, x1 * width, y1 * height
    x0, x1 = (int(round(min(max(v, 0), width))) for v in (x0, x1))
    y0, y1 = (int(round(min(max(v, 0), height))) for v in (y0, y1))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"empty box: {text}")
    return x0, y0, x1, y1


def focus_mask(boxes, width: int, height: int) -> np.ndarray:
    """(H, W) bool mask that is True inside any of the pixel *boxes*."""
    mask = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = True
    return mask


def focus_tag(mask: np.ndarray) -> str:
    """Short id of a mask for run names, so runs with different boxes never collide."""
    return hashlib.sha1(np.packbits(mask).tobytes()).hexdigest()[:6]
