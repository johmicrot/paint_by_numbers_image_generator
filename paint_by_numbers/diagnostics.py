"""Diagnostic renderings that show what a processing step changed."""

import logging

import cv2
import numpy as np
from PIL import Image, ImageDraw
from skimage.segmentation import find_boundaries

from paint_by_numbers.utils import load_font

logger = logging.getLogger(__name__)

JOINED_RGB = (230, 30, 30)     # boundary that existed before and is gone after
ADDED_RGB = (20, 170, 60)      # boundary that only exists after
KEPT_RGB = (70, 70, 70)


def render_palette_joins(
    quantized_rgb: np.ndarray, idx_before: np.ndarray, idx_after: np.ndarray, path: str, tolerance: int = 2,
) -> dict:
    """Draw *quantized_rgb* with boundaries coloured by how palette separation changed them.

    Boundaries present only in *idx_before* (shapes that were joined) are red,
    boundaries present only in *idx_after* (new divisions) are green, and
    boundaries common to both are grey. A boundary counts as common if the
    other map has one within *tolerance* px, so small shifts are not flagged.
    """
    before = find_boundaries(idx_before, mode="inner", connectivity=1)
    after = find_boundaries(idx_after, mode="inner", connectivity=1)
    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    near_after = cv2.dilate(after.astype(np.uint8), kernel).astype(bool)
    near_before = cv2.dilate(before.astype(np.uint8), kernel).astype(bool)
    joined = before & ~near_after
    added = after & ~near_before
    kept = after & ~added

    # Lighten the fill so the lines read clearly, then paint the three classes.
    out = (quantized_rgb.astype(np.float32) * 0.45 + 255 * 0.55).astype(np.uint8)
    out[kept] = KEPT_RGB
    thick = np.ones((3, 3), np.uint8)
    out[cv2.dilate(joined.astype(np.uint8), thick).astype(bool)] = JOINED_RGB
    out[cv2.dilate(added.astype(np.uint8), thick).astype(bool)] = ADDED_RGB

    img = Image.fromarray(out)
    strip = Image.new("RGB", (img.width, 30), "white")
    draw = ImageDraw.Draw(strip)
    font = load_font(15)
    x = 8
    for colour, text in ((JOINED_RGB, "boundary removed: shapes joined"),
                         (ADDED_RGB, "boundary added by re-spent colour"),
                         (KEPT_RGB, "unchanged")):
        draw.rectangle([(x, 8), (x + 14, 22)], fill=colour)
        draw.text((x + 20, 6), text, fill="black", font=font)
        x += 20 + draw.textlength(text, font=font) + 28
    full = Image.new("RGB", (img.width, img.height + strip.height), "white")
    full.paste(img, (0, 0))
    full.paste(strip, (0, img.height))
    full.save(path)

    stats = {"boundary_px_joined": int(joined.sum()), "boundary_px_added": int(added.sum()),
             "boundary_px_kept": int(kept.sum())}
    logger.info("Palette joins: %d boundary px removed, %d added, %d kept -> %s",
                stats["boundary_px_joined"], stats["boundary_px_added"], stats["boundary_px_kept"], path)
    return stats
