"""Region geometry (outlines, number placement) and raster rendering.

Numbers are placed at each region's pole of inaccessibility, the point
farthest from any boundary, and sized by the radius of the circle that fits
there. A region too small for that gets a smaller number, fitted to its shape,
so every region on the sheet says which paint it takes. Outlines are traced once as simplified polygons and shared by the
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

MIN_FONT_MM = 2.0          # smallest regular printed number height
MAX_FONT_MM = 7.0
MIN_LABEL_RADIUS_MM = 1.0  # regions whose inscribed radius is below this are too narrow for MIN_FONT_MM
SMALL_FONT_MM = 1.3        # smallest number height used to make a number fit a small region
LABEL_MARGIN_MM = 0.1      # clearance between a fitted number and its region's outline
FIT_STEPS = 5              # sizes tried between MIN_FONT_MM and the smallest
FIT_GRID_PX_PER_MM = 10.0  # numbers are fitted on a grid at least this fine

# One-character paint labels: 1 to 9, capitals, then lower case. Left out are
# I, O, i, j, l and o (read as 1 or 0), lower-case letters shaped like their
# capital, letters with a descender, and the widest letters, which fit a small
# region no better than two digits do.
LABEL_CHARS = "123456789" "ABCDEFGHJKLNPRSTUVXYZ" "abdefhknrt"


def paint_labels(n_colors: int, style: str = "letters") -> list:
    """The label of every paint, in palette order.

    style "numbers" gives 1, 2, 3, ... and "letters" gives one character per
    paint from LABEL_CHARS; paints beyond those keep their number, which no
    other paint can have.
    """
    if style == "numbers":
        return [str(i + 1) for i in range(n_colors)]
    if style != "letters":
        raise ValueError(f"unknown label style: {style}")
    return [LABEL_CHARS[i] if i < len(LABEL_CHARS) else str(i + 1) for i in range(n_colors)]
FONT_PER_RADIUS = 1.3      # font size = inscribed radius * this


@dataclass
class RegionGeometry:
    """Outline polygons and number placement for one region (native pixel coords)."""
    outlines: list = field(default_factory=list)   # list of (n, 2) float32 xy arrays
    pole: tuple = (0.0, 0.0)                        # (x, y)
    radius: float = 0.0                             # inscribed circle radius
    area: int = 0
    number_xy: tuple = (0.0, 0.0)                   # centre of the number, set by place_numbers
    number_size: float = 0.0                        # font size in px; 0 = no number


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


def _text_box_em(text: str) -> tuple:
    """(width, height) of the drawn glyphs of *text*, as fractions of the font size."""
    if text not in _TEXT_BOX_CACHE:
        try:
            l, t, r, b = load_font(200).getbbox(text)
            _TEXT_BOX_CACHE[text] = ((r - l) / 200.0, (b - t) / 200.0)
        except (AttributeError, ValueError, TypeError):   # bitmap fallback font
            _TEXT_BOX_CACHE[text] = (0.7 * len(text), 0.73)
    return _TEXT_BOX_CACHE[text]


_TEXT_BOX_CACHE: dict = {}


def _best_box_centre(mask: np.ndarray, depth: np.ndarray, box_w: float, box_h: float):
    """Where a box_w x box_h box (px) centred in *mask* covers the most of it.

    Returns ((x, y) centre in mask coordinates, fits) where *fits* says the box
    lies entirely inside the mask. Among equally good spots the one deepest
    inside the region (largest *depth*) wins.
    """
    kw, kh = max(1, int(np.ceil(box_w))), max(1, int(np.ceil(box_h)))
    cover = cv2.boxFilter(mask.astype(np.float32), -1, (kw, kh), normalize=True, borderType=cv2.BORDER_CONSTANT)
    best = float(cover.max())
    y, x = np.unravel_index(int(np.where(cover >= best - 1e-6, depth, -1.0).argmax()), cover.shape)
    # the filter's anchor is at (k // 2); the box centre sits k / 2 from its first pixel
    return (x - kw // 2 + kw / 2.0, y - kh // 2 + kh / 2.0), best >= 1.0 - 1e-6


def place_numbers(
    comp: np.ndarray, geoms: list, labels: list, px_per_mm: float,
    small_number_mm: float = SMALL_FONT_MM,
) -> dict:
    """Choose where each region's number (its paint label) goes and how tall it is.

    *labels* holds the text for each region, in region order.

    Sets ``number_xy`` and ``number_size`` (native px, 0 = no number) on every
    geometry. A region with room keeps the simple rule: the number sits at the
    pole, FONT_PER_RADIUS times the inscribed radius tall, at most MAX_FONT_MM.
    A region too small for a MIN_FONT_MM number that way gets the largest size
    between *small_number_mm* and MIN_FONT_MM whose text box, plus a margin,
    lies entirely inside the region, at the spot where it fits deepest. If even
    the smallest size does not fit, it goes where it covers the most of its own
    region, so it spills as little as possible onto the neighbours.

    With *small_number_mm* = 0 every number sits at the pole and regions with an
    inscribed radius under MIN_LABEL_RADIUS_MM get none.

    Returns counts: ``small`` numbers below MIN_FONT_MM, ``spilling`` numbers
    that do not fit inside their region, ``unlabeled`` regions with no number.
    """
    counts = {"small": 0, "spilling": 0, "unlabeled": 0}
    min_px, max_px = MIN_FONT_MM * px_per_mm, MAX_FONT_MM * px_per_mm
    for g in geoms:
        g.number_xy = g.pole
        g.number_size = float(np.clip(g.radius * FONT_PER_RADIUS, min_px, max_px))
    if small_number_mm <= 0:
        for g in geoms:
            if g.radius < MIN_LABEL_RADIUS_MM * px_per_mm:
                g.number_size = 0.0
                counts["unlabeled"] += 1
        return counts

    small_px = min(small_number_mm, MIN_FONT_MM) * px_per_mm
    sizes = np.geomspace(min_px, small_px, FIT_STEPS) if small_px < min_px else [min_px]
    margin = 2.0 * LABEL_MARGIN_MM * px_per_mm
    up = max(1, int(np.ceil(FIT_GRID_PX_PER_MM / px_per_mm)))   # fit on a finer grid for small images
    objs = ndi.find_objects(comp + 1, max_label=len(geoms))
    for rid, (g, label, sl) in enumerate(zip(geoms, labels, objs)):
        if sl is None or g.radius * FONT_PER_RADIUS >= min_px:
            continue
        ys, xs = sl
        mask = np.pad(comp[sl] == rid, 1).astype(np.uint8)
        if up > 1:
            mask = cv2.resize(mask, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
        depth = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        w_em, h_em = _text_box_em(str(label))
        for size in sizes:
            centre, fits = _best_box_centre(mask, depth, (w_em * size + margin) * up, (h_em * size + margin) * up)
            if fits:
                break
        g.number_size = float(size)
        g.number_xy = (xs.start - 1 + centre[0] / up, ys.start - 1 + centre[1] / up)
        counts["small"] += size < min_px - 1e-6
        counts["spilling"] += not fits
    return counts


def _draw_centered(draw: ImageDraw.ImageDraw, xy, text: str, font) -> None:
    try:
        draw.text(xy, text, fill="black", font=font, anchor="mm")
    except (ValueError, TypeError):   # bitmap fallback font has no anchors
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        draw.text((xy[0] - (r - l) / 2, xy[1] - (b - t) / 2), text, fill="black", font=font)


def render_labeled_rasters(
    quantized_rgb: np.ndarray,
    geoms: list,
    labels: list,
    border_color,
    output_dir: str,
    param_str: str,
    scale: float = 2.0,
) -> None:
    """Write labeled_{param}.png (colour fill) and labeled_outline_{param}.png (white).

    Numbers are drawn where place_numbers put them.
    """
    h, w = quantized_rgb.shape[:2]
    size = (int(round(w * scale)), int(round(h * scale)))
    border = tuple(int(c) for c in border_color)
    line_w = max(1, int(round(scale)))

    colored = Image.fromarray(quantized_rgb).resize(size, Image.Resampling.NEAREST)
    white = Image.new("RGB", size, "white")

    fonts = {}
    for img in (colored, white):
        draw = ImageDraw.Draw(img)
        for g in geoms:
            for pts in g.outlines:
                xy = [(float(x) * scale, float(y) * scale) for x, y in pts]
                xy.append(xy[0])
                draw.line(xy, fill=border, width=line_w, joint="curve")
        for g, label in zip(geoms, labels):
            if g.number_size <= 0:
                continue
            fs = int(round(g.number_size * scale))
            if fs not in fonts:
                fonts[fs] = load_font(fs)
            _draw_centered(draw, (g.number_xy[0] * scale, g.number_xy[1] * scale), str(label), fonts[fs])

    os.makedirs(output_dir, exist_ok=True)
    colored.save(os.path.join(output_dir, f"labeled_{param_str}.png"))
    white.save(os.path.join(output_dir, f"labeled_outline_{param_str}.png"))
