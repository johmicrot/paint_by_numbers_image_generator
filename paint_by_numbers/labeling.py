"""Region geometry (outlines, number placement) and raster rendering.

Numbers are placed at each region's pole of inaccessibility, the point
farthest from any boundary, and sized by the radius of the circle that fits
there. Outlines are traced once as simplified polygons and shared by the
raster and SVG outputs so both show the same lines.
"""

import logging
import os
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage import measure

from paint_by_numbers.utils import load_font

logger = logging.getLogger(__name__)

MIN_FONT_MM = 2.0          # smallest printed number height
MAX_FONT_MM = 7.0
MIN_LABEL_RADIUS_MM = 1.0  # regions whose inscribed radius is below this get no number
FONT_PER_RADIUS = 1.3      # font size = inscribed radius * this


@dataclass
class RegionGeometry:
    """Outline polygons and number anchor for one region (native pixel coords)."""
    outlines: list = field(default_factory=list)   # list of (n, 2) float32 xy arrays
    pole: tuple = (0.0, 0.0)                        # (x, y)
    radius: float = 0.0                             # inscribed circle radius
    area: int = 0


def analyze_regions(comp: np.ndarray, n_regions: int, simplify_eps: float = 0.75) -> list:
    """Trace outlines and find the pole of inaccessibility for every region.

    Parameters
    ----------
    comp         : (H, W) int32 region ids 0..n_regions-1
    n_regions    : number of regions
    simplify_eps : Douglas-Peucker tolerance in px for outline simplification
    """
    geoms = [RegionGeometry() for _ in range(n_regions)]
    objs = ndi.find_objects(comp + 1, max_label=n_regions)

    for rid, sl in enumerate(objs):
        if sl is None:
            continue
        ys, xs = sl
        mask = np.pad(comp[sl] == rid, 1)
        g = geoms[rid]
        g.area = int(mask.sum())

        edt = ndi.distance_transform_edt(mask)
        flat = int(edt.argmax())
        py, px = divmod(flat, mask.shape[1])
        g.radius = float(edt.flat[flat])
        g.pole = (xs.start + px - 1 + 0.5, ys.start + py - 1 + 0.5)

        # Iso-contours at 0.5 run exactly along pixel edges, so two adjacent
        # regions trace the same line and the sheet shows one outline, not two.
        for c in measure.find_contours(mask.astype(np.float32), 0.5):
            pts = np.column_stack([c[:, 1], c[:, 0]]).astype(np.float32)   # (x, y)
            if len(pts) >= 3:
                approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), simplify_eps, True).reshape(-1, 2)
                if len(approx) >= 3:
                    pts = approx
            if len(pts) < 2:
                continue
            pts[:, 0] += xs.start - 1 + 0.5
            pts[:, 1] += ys.start - 1 + 0.5
            g.outlines.append(pts)

    return geoms


def number_font_size(radius: float, px_per_mm: float) -> float:
    """Font size in native px for a region with inscribed radius *radius* px,
    clamped so the printed number is between MIN_FONT_MM and MAX_FONT_MM tall."""
    return float(np.clip(radius * FONT_PER_RADIUS, MIN_FONT_MM * px_per_mm, MAX_FONT_MM * px_per_mm))


def label_fits(radius: float, px_per_mm: float) -> bool:
    """Whether a region with inscribed radius *radius* px can hold a legible number."""
    return radius >= MIN_LABEL_RADIUS_MM * px_per_mm


def _draw_centered(draw: ImageDraw.ImageDraw, xy, text: str, font) -> None:
    try:
        draw.text(xy, text, fill="black", font=font, anchor="mm")
    except (ValueError, TypeError):   # bitmap fallback font has no anchors
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        draw.text((xy[0] - (r - l) / 2, xy[1] - (b - t) / 2), text, fill="black", font=font)


def render_labeled_rasters(
    quantized_rgb: np.ndarray,
    geoms: list,
    numbers: np.ndarray,
    border_color,
    output_dir: str,
    param_str: str,
    scale: float = 2.0,
    *,
    px_per_mm: float,
) -> int:
    """Write labeled_{param}.png (colour fill) and labeled_outline_{param}.png (white).

    *px_per_mm* is the print scale; it sets the number sizes.
    Returns the number of regions too small to receive a number.
    """
    h, w = quantized_rgb.shape[:2]
    size = (int(round(w * scale)), int(round(h * scale)))
    border = tuple(int(c) for c in border_color)
    line_w = max(1, int(round(scale)))

    colored = Image.fromarray(quantized_rgb).resize(size, Image.Resampling.NEAREST)
    white = Image.new("RGB", size, "white")

    fonts = {}
    skipped = 0
    for img in (colored, white):
        draw = ImageDraw.Draw(img)
        for g in geoms:
            for pts in g.outlines:
                xy = [(float(x) * scale, float(y) * scale) for x, y in pts]
                xy.append(xy[0])
                draw.line(xy, fill=border, width=line_w, joint="curve")
        skipped = 0
        for g, n in zip(geoms, numbers):
            if not label_fits(g.radius, px_per_mm):
                skipped += 1
                continue
            fs = int(round(number_font_size(g.radius, px_per_mm) * scale))
            if fs not in fonts:
                fonts[fs] = load_font(fs)
            _draw_centered(draw, (g.pole[0] * scale, g.pole[1] * scale), str(int(n)), fonts[fs])

    os.makedirs(output_dir, exist_ok=True)
    colored.save(os.path.join(output_dir, f"labeled_{param_str}.png"))
    white.save(os.path.join(output_dir, f"labeled_outline_{param_str}.png"))
    return skipped
