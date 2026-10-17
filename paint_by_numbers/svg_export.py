"""Resolution-independent SVG output of the paint-by-numbers sheet."""

import logging

import numpy as np

from paint_by_numbers.labeling import MIN_LABEL_RADIUS, number_font_size

logger = logging.getLogger(__name__)


def _hex(rgb) -> str:
    return "#{:02X}{:02X}{:02X}".format(*(int(c) for c in rgb))


def _path_d(outlines) -> str:
    parts = []
    for pts in outlines:
        if len(pts) < 2:
            continue
        parts.append("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + " Z")
    return " ".join(parts)


def write_svg(
    path: str,
    width_px: int,
    height_px: int,
    geoms: list,
    numbers: np.ndarray,
    *,
    fills_rgb=None,
    border_rgb=(50, 50, 50),
    stroke_width: float = 0.6,
    print_width_cm: float = None,
) -> None:
    """Write an SVG with optional colour fills, region outlines and numbers.

    Parameters
    ----------
    path           : output file
    width_px, height_px : native image size; becomes the viewBox
    geoms          : RegionGeometry list from labeling.analyze_regions
    numbers        : (n,) 1-based paint number per region
    fills_rgb      : (n, 3) uint8 fill colour per region, or None for outline only
    border_rgb     : outline colour
    stroke_width   : outline width in viewBox px
    print_width_cm : if given, sets the physical width so the file prints to size
    """
    size_attr = ""
    if print_width_cm:
        w_mm = print_width_cm * 10.0
        h_mm = w_mm * height_px / width_px
        size_attr = f' width="{w_mm:.1f}mm" height="{h_mm:.1f}mm"'

    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width_px} {height_px}"{size_attr}>\n')
        f.write(f'<rect width="{width_px}" height="{height_px}" fill="#FFFFFF"/>\n')

        if fills_rgb is not None:
            f.write('<g id="fills" fill-rule="evenodd" stroke="none">\n')
            for g, rgb in zip(geoms, fills_rgb):
                d = _path_d(g.outlines)
                if d:
                    f.write(f'<path d="{d}" fill="{_hex(rgb)}"/>\n')
            f.write("</g>\n")

        f.write(f'<g id="outlines" fill="none" stroke="{_hex(border_rgb)}" '
                f'stroke-width="{stroke_width}" stroke-linejoin="round">\n')
        for g in geoms:
            d = _path_d(g.outlines)
            if d:
                f.write(f'<path d="{d}"/>\n')
        f.write("</g>\n")

        f.write('<g id="numbers" font-family="DejaVu Sans, Arial, Helvetica, sans-serif" '
                'font-weight="bold" text-anchor="middle" fill="#000000">\n')
        for g, n in zip(geoms, numbers):
            if g.radius < MIN_LABEL_RADIUS:
                continue
            fs = number_font_size(g.radius)
            x, y = g.pole
            f.write(f'<text x="{x:.1f}" y="{y + 0.36 * fs:.1f}" font-size="{fs:.1f}">{int(n)}</text>\n')
        f.write("</g>\n</svg>\n")

    logger.info("SVG saved: %s", path)
