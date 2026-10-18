"""Colour fidelity: how far the quantised result is from the original photo.

The per-pixel colour difference (CIEDE2000) between the photo and the
quantised image is summarised into a score and rendered as a heatmap,
so palette failures (banded gradients, lost detail, a face that went flat)
show up as bright areas instead of having to be spotted by eye.
"""

import logging

import cv2
import numpy as np
from PIL import Image, ImageDraw
from skimage import color

from paint_by_numbers.utils import load_font

logger = logging.getLogger(__name__)

HEATMAP_MAX_DELTA_E = 20.0   # delta E mapped to the top of the colour scale; fixed so runs compare


def delta_e_map(image_rgb: np.ndarray, centers_lab: np.ndarray, idx: np.ndarray, max_width: int = 1400) -> np.ndarray:
    """Per-pixel CIEDE2000 between *image_rgb* and the palette colour at *idx*.

    Computed at most *max_width* wide (area-averaged photo, nearest index map):
    CIEDE2000 is heavy, and the score and heatmap do not need full resolution.
    """
    h, w = idx.shape
    if w > max_width:
        size = (max_width, max(1, int(round(h * max_width / w))))
        image_rgb = cv2.resize(image_rgb, size, interpolation=cv2.INTER_AREA)
        idx = cv2.resize(idx.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(np.int32)
    lab = color.rgb2lab(image_rgb)
    return color.deltaE_ciede2000(lab, centers_lab.astype(np.float64)[idx]).astype(np.float32)


def fidelity_stats(de: np.ndarray) -> dict:
    return {
        "delta_e_mean": round(float(de.mean()), 2),
        "delta_e_p95": round(float(np.percentile(de, 95)), 2),
        "delta_e_max": round(float(de.max()), 2),
    }


def _colormap(values_0_255: np.ndarray) -> np.ndarray:
    bgr = cv2.applyColorMap(values_0_255, cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def render_heatmap(de: np.ndarray, path: str, max_width: int = 1400) -> None:
    """Write *de* as an inferno heatmap with a labelled scale bar underneath."""
    h, w = de.shape
    if w > max_width:
        de = cv2.resize(de, (max_width, max(1, int(round(h * max_width / w)))), interpolation=cv2.INTER_AREA)
    scaled = np.clip(de / HEATMAP_MAX_DELTA_E * 255.0, 0, 255).astype(np.uint8)
    heat = Image.fromarray(_colormap(scaled))

    bar_h, text_h = 18, 24
    legend = Image.new("RGB", (heat.width, bar_h + text_h), "white")
    ramp = np.tile(np.linspace(0, 255, heat.width).astype(np.uint8), (bar_h, 1))
    legend.paste(Image.fromarray(_colormap(ramp)), (0, 0))
    draw = ImageDraw.Draw(legend)
    font = load_font(14)
    draw.text((2, bar_h + 3), "0", fill="black", font=font)
    draw.text((heat.width // 2 - 8, bar_h + 3), f"{HEATMAP_MAX_DELTA_E / 2:g}", fill="black", font=font)
    draw.text((heat.width - 110, bar_h + 3), f"{HEATMAP_MAX_DELTA_E:g}+  delta E 2000", fill="black", font=font)

    out = Image.new("RGB", (heat.width, heat.height + legend.height), "white")
    out.paste(heat, (0, 0))
    out.paste(legend, (0, heat.height))
    out.save(path)
