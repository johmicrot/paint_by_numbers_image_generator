"""CLI entry point for the Paint-by-Numbers grid search."""

import argparse
import csv
import logging
import os
import math
import time
from itertools import product

import numpy as np
from PIL import Image

from paint_by_numbers.pipeline import run_single_config

logger = logging.getLogger(__name__)


def _crop_grid_center(image: np.ndarray, fraction: float) -> np.ndarray:
    """Crop the centre of *image*, preserving its aspect ratio.

    fraction : fraction of image area to keep (e.g. 0.25 = centre 25%)
    """
    h, w = image.shape[:2]
    scale = math.sqrt(fraction)
    new_h = max(1, int(h * scale))
    new_w = max(1, int(w * scale))
    y0 = (h - new_h) // 2
    x0 = (w - new_w) // 2
    logger.info("Grid crop: %d x %d centre region (%.0f%% of %d x %d)",
                new_w, new_h, fraction * 100, w, h)
    return image[y0:y0 + new_h, x0:x0 + new_w]


def _crop_preview(image: np.ndarray, crop_fraction: float, center_xy: tuple) -> np.ndarray:
    """Crop a square region from *image* for fast preview runs.

    crop_fraction : fraction of image *area* to keep (0.2 = 20%)
    center_xy     : (cx, cy) as fractions of width/height (0-1)
    """
    h, w = image.shape[:2]
    cx_frac, cy_frac = center_xy
    side = max(1, int(math.sqrt(crop_fraction) * min(h, w)))
    cx, cy = int(cx_frac * w), int(cy_frac * h)
    x0 = max(0, min(cx - side // 2, w - side))
    y0 = max(0, min(cy - side // 2, h - side))
    logger.info("Preview crop: %d x %d region at (%d, %d) -- %.0f%% of %d x %d",
                side, side, x0, y0, crop_fraction * 100, w, h)
    return image[y0:y0 + side, x0:x0 + side]


def _load_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def parse_arguments():
    p = argparse.ArgumentParser(description="Paint-by-Numbers image generator")

    p.add_argument("--input", default="images/crete.jpg",
                   help="Path to the source image.")
    p.add_argument("--outdir", default="results/GS1",
                   help="Output directory; each configuration goes in <outdir>/runs/<params>/.")

    # --- Grid-search parameters (all accept one or more values) ---
    p.add_argument("--colors", type=int, nargs="+", default=[50],
                   help="Number of palette colours (max 255).")
    p.add_argument("--smooth", type=float, nargs="+", default=[22],
                   help="Mean-shift colour radius (0-255 units). Higher flattens more texture "
                        "into single patches; 0 disables smoothing.")
    p.add_argument("--min_area", type=int, nargs="+", default=[150],
                   help="Minimum region area in pixels. Smaller regions are merged into the "
                        "closest-coloured neighbour.")
    p.add_argument("--boundary_sigma", type=float, nargs="+", default=[1.5],
                   help="Gaussian sigma (px) used to round off region boundaries. 0 disables.")
    p.add_argument("--gc_lambda", type=float, nargs="+", default=[8],
                   help="Graph-cut boundary cost, in delta E per boundary pixel. Labels are chosen to "
                        "minimise colour error plus this cost for every pixel of region boundary, so "
                        "higher values dissolve speckle and straighten edges. 0 disables.")

    # --- Single-value parameters ---
    p.add_argument("--min_width", type=int, nargs="+", default=[3],
                   help="Minimum region width in pixels; narrower parts are reassigned.")
    p.add_argument("--spatial_radius", type=int, default=None,
                   help="Mean-shift spatial radius in px at the working width (default: ~1%% of it).")
    p.add_argument("--work_width", type=int, default=1400,
                   help="Run the smoothing step at this width when the image is wider, then upsample. "
                        "Keeps run time bounded on large photos. 0 = always full resolution.")
    p.add_argument("--gc_cycles", type=int, default=1,
                   help="Graph-cut passes over the palette. The first pass does nearly all the work.")
    p.add_argument("--min_palette_delta_e", type=float, default=4.0,
                   help="Minimum CIEDE2000 distance between any two palette colours. Closer pairs are "
                        "merged and the slot re-spent where colour error is largest. 0 disables. "
                        "Roughly: 2 is barely visible side by side, 4 is clearly different.")
    p.add_argument("--skin-boost", action="store_true",
                   help="Oversample light skin tones and seed skin colours into the palette. "
                        "Use for portraits.")
    p.add_argument("--label_scale_factor", type=float, default=2,
                   help="Upscale factor for the labeled PNG outputs.")
    p.add_argument("--border", default="50,50,50",
                   help="RGB outline colour, e.g. '50,50,50'.")
    p.add_argument("--print_width_cm", type=float, default=70.0,
                   help="Physical width written into the SVGs so they print to size. 0 to omit.")
    p.add_argument("--seed", type=int, default=0,
                   help="Random seed for palette fitting.")
    p.add_argument("--save", action="store_true",
                   help="Write the colour sheet, labeled PNGs and SVGs (not just the preview).")
    p.add_argument("--debug", action="store_true",
                   help="Verbose logging and intermediate images (smoothed, pre-cleanup).")
    p.add_argument("--no-cache", action="store_true",
                   help="Force recomputation even if cached results exist.")

    # --- Crops for fast parameter tuning ---
    p.add_argument("--grid-crop", type=float, default=None, metavar="FRACTION",
                   help="Crop the centre of the image before processing, preserving aspect ratio. "
                        "E.g. --grid-crop 0.25 keeps the centre 25%% of the area.")
    p.add_argument("--preview", action="store_true",
                   help="Crop a small square region of the image before processing.")
    p.add_argument("--preview_crop", type=float, default=0.2,
                   help="Fraction of the image area to keep in preview mode (default: 0.2).")
    p.add_argument("--preview_center", default="0.5,0.33",
                   help="Centre of the preview crop as 'X,Y' fractions (default: '0.5,0.33').")

    return p.parse_args()


def main():
    args = parse_arguments()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("PIL").setLevel(logging.INFO)

    try:
        border_color = np.array([int(c) for c in args.border.split(",")], dtype=np.uint8)
        if border_color.size != 3:
            raise ValueError
    except ValueError:
        raise SystemExit('Error: --border must be "R,G,B" e.g. "50,50,50"')

    if any(c < 2 or c > 255 for c in args.colors):
        raise SystemExit("Error: --colors values must be between 2 and 255")

    preview_center = None
    if args.preview:
        try:
            parts = [float(v) for v in args.preview_center.split(",")]
            if len(parts) != 2:
                raise ValueError
            preview_center = (parts[0], parts[1])
        except ValueError:
            raise SystemExit('Error: --preview_center must be "X,Y" e.g. "0.5,0.33"')

    image = _load_rgb(args.input)
    logger.info("Loaded %s (%d x %d)", args.input, image.shape[1], image.shape[0])
    if args.grid_crop is not None:
        image = _crop_grid_center(image, args.grid_crop)
    if args.preview:
        image = _crop_preview(image, args.preview_crop, preview_center)
    image = np.ascontiguousarray(image)

    # Order the grid so runs sharing a smoothed image / palette are adjacent and the
    # stage cache gets maximal reuse.
    param_grid = list(product(args.smooth, args.colors, args.gc_lambda, args.min_area, args.boundary_sigma, args.min_width))
    total = len(param_grid)
    t_start = time.time()
    results = []
    stage_cache: dict = {}

    for i, (smooth, color_count, gc_lambda, min_area, boundary_sigma, min_width) in enumerate(param_grid, 1):
        logger.info("[%d/%d] colors=%d smooth=%s gc_lambda=%s min_area=%d boundary_sigma=%s min_width=%d  (%.0fs elapsed)",
                    i, total, color_count, smooth, gc_lambda, min_area, boundary_sigma, min_width, time.time() - t_start)
        stats = run_single_config(
            image=image,
            outdir=args.outdir,
            color_count=int(color_count),
            smooth=float(smooth),
            min_area=int(min_area),
            boundary_sigma=float(boundary_sigma),
            min_width=int(min_width),
            spatial_radius=args.spatial_radius,
            work_width=args.work_width,
            skin_boost=args.skin_boost,
            min_palette_delta_e=args.min_palette_delta_e,
            gc_lambda=float(gc_lambda),
            gc_cycles=args.gc_cycles,
            save=args.save,
            debug=args.debug,
            no_cache=args.no_cache,
            label_scale_factor=args.label_scale_factor,
            border_color=border_color,
            print_width_cm=args.print_width_cm or None,
            seed=args.seed,
            run_index=i,
            stage_cache=stage_cache,
        )
        results.append(stats)

    elapsed = time.time() - t_start
    logger.info("Grid search complete: %d configuration(s) in %.1fs -> %s", total, elapsed, args.outdir)
    if total > 1:
        logger.info("%-50s %7s %7s %10s %12s %8s %6s", "params", "colours", "regions", "min area", "median area", "dE mean", "secs")
        for s in results:
            logger.info("%-50s %7d %7d %10d %12.0f %8.1f %6.1f",
                        s["params"], s["colors"], s["regions"], s["area_min"], s["area_median"],
                        s["delta_e_mean"], s["seconds"])
        summary_path = os.path.join(args.outdir, "grid_summary.csv")
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        logger.info("Summary written to %s", summary_path)
    if not args.save:
        logger.info("Tip: re-run with --save to generate the colour sheet, labeled images and SVGs.")


if __name__ == "__main__":
    main()
