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

from paint_by_numbers.focus import focus_mask, parse_focus_box
from paint_by_numbers.mixing import available_paint_sets
from paint_by_numbers.pipeline import run_single_config

logger = logging.getLogger(__name__)

# ISO / North American paper sizes as (short side, long side) in cm.
PAPER_SIZES_CM = {
    "a5": (14.8, 21.0), "a4": (21.0, 29.7), "a3": (29.7, 42.0), "a2": (42.0, 59.4),
    "a1": (59.4, 84.1), "a0": (84.1, 118.9), "letter": (21.59, 27.94), "tabloid": (27.94, 43.18),
}


def paper_width_cm(paper: str, width_px: int, height_px: int) -> float:
    """Print width for *paper*: a portrait image fills the short side, a landscape one the long side."""
    short, long = PAPER_SIZES_CM[paper.lower()]
    return short if height_px >= width_px else long


def _crop_grid_center(image: np.ndarray, fraction: float) -> tuple:
    """(rows, columns) slices for the centre of *image*, preserving its aspect ratio.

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
    return slice(y0, y0 + new_h), slice(x0, x0 + new_w)


def _crop_preview(image: np.ndarray, crop_fraction: float, center_xy: tuple) -> tuple:
    """(rows, columns) slices for a square region of *image* for fast preview runs.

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
    return slice(y0, y0 + side), slice(x0, x0 + side)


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
    p.add_argument("--min_size_mm", type=float, nargs="+", default=[10],
                   help="Smallest region on the printed sheet, as the side of a square of equal "
                        "area in mm. Smaller regions are merged into the closest-coloured neighbour.")
    p.add_argument("--min_width_mm", type=float, nargs="+", default=[2],
                   help="Narrowest part of any region on the printed sheet, in mm; narrower parts "
                        "are reassigned.")
    p.add_argument("--boundary_sigma", type=float, nargs="+", default=[1.5],
                   help="Gaussian sigma (px) used to round off region boundaries. 0 disables.")
    p.add_argument("--gc_lambda", type=float, nargs="+", default=[8],
                   help="Graph-cut boundary cost, in delta E per boundary pixel. Labels are chosen to "
                        "minimise colour error plus this cost for every pixel of region boundary, so "
                        "higher values dissolve speckle and straighten edges. 0 disables.")
    p.add_argument("--saturation", type=float, nargs="+", default=[1.0],
                   help="Saturation boost applied to the photo before anything else. 1 = unchanged. "
                        "Try 1.2 to 1.5 when oranges and browns come out beige or grey.")
    p.add_argument("--contrast", type=float, nargs="+", default=[1.0],
                   help="Contrast boost applied to the photo before anything else: lifts light tones "
                        "and deepens dark ones, black and white stay in place. 1 = unchanged. "
                        "Try 1.1 to 1.3 when whites come out grey.")
    p.add_argument("--brightness", type=float, nargs="+", default=[1.0],
                   help="Brightness boost applied to the photo before anything else: lifts everything "
                        "between black and white, mid tones the most. 1 = unchanged. Try 1.15 to 1.3 "
                        "when white fur in shade comes out grey.")
    p.add_argument("--focus_weight", type=float, nargs="+", default=[8],
                   help="How many times a pixel inside --focus counts when the palette is chosen. "
                        "1 = no effect. Ignored without --focus.")
    p.add_argument("--focus_min_size_mm", type=float, nargs="+", default=[2],
                   help="Smallest region inside the --focus boxes, as the side of a square of equal "
                        "area in mm. Never larger than --min_size_mm. Ignored without --focus.")
    p.add_argument("--focus_min_width_mm", type=float, nargs="+", default=[1],
                   help="Narrowest part of any region inside the --focus boxes, in mm. Never larger "
                        "than --min_width_mm. Ignored without --focus.")

    # --- Single-value parameters ---
    p.add_argument("--print_width_cm", type=float, default=70.0,
                   help="Width of the printed sheet. Sets the pixels-per-mm scale that the _mm "
                        "parameters, number sizes and SVG page size are derived from.")
    p.add_argument("--paper", choices=sorted(PAPER_SIZES_CM), default=None,
                   help="Paper size preset; sets the print width from the image orientation "
                        "(a portrait photo fills the short side). Overrides --print_width_cm.")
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
    p.add_argument("--focus", nargs="+", default=None, metavar="X0,Y0,X1,Y1",
                   help="One or more boxes around the subject (left,top,right,bottom), as fractions of "
                        "the full image or in pixels. Pixels inside get more weight in the palette, so "
                        "more paints go to the subject.")
    p.add_argument("--label_scale_factor", type=float, default=2,
                   help="Upscale factor for the labeled PNG outputs.")
    p.add_argument("--labels", choices=["letters", "numbers"], default="letters",
                   help="How paints are labelled on the sheet and the colour sheet. letters: one "
                        "character per paint (1 to 9, then letters), which fits small regions. "
                        "numbers: 1, 2, 3, ...")
    p.add_argument("--paint_set", choices=available_paint_sets(), default=None,
                   help="Limit the paints to colours this set of tubes can mix, and print a mixing recipe "
                        "for every paint on the colour sheet. Default: any colour, no recipes.")
    p.add_argument("--small_number_mm", type=float, default=1.3,
                   help="Smallest number height. A region too small for a 2 mm number gets the largest "
                        "size down to this one that fits inside it. 0 restores the old rule: every "
                        "number at least 2 mm, and none in regions under 2 mm across.")
    p.add_argument("--border", default="50,50,50",
                   help="RGB outline colour, e.g. '50,50,50'.")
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

    if args.small_number_mm < 0:
        raise SystemExit("Error: --small_number_mm must be 0 or more")
    if any(v <= 0 for v in args.saturation + args.contrast + args.brightness):
        raise SystemExit("Error: --saturation, --contrast and --brightness must be positive")
    if any(w <= 0 for w in args.focus_weight):
        raise SystemExit("Error: --focus_weight must be positive")
    if any(v <= 0 for v in args.focus_min_size_mm + args.focus_min_width_mm):
        raise SystemExit("Error: --focus_min_size_mm and --focus_min_width_mm must be positive")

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
    print_width_cm = args.print_width_cm
    if args.paper:
        print_width_cm = paper_width_cm(args.paper, image.shape[1], image.shape[0])
    if not print_width_cm or print_width_cm <= 0:
        raise SystemExit("Error: --print_width_cm must be positive (or use --paper)")
    # Scale from the full image, so crops keep the same physical region sizes.
    px_per_mm = image.shape[1] / (print_width_cm * 10.0)
    logger.info("Print width %.1f cm -> %.2f px/mm", print_width_cm, px_per_mm)
    focus = None
    if args.focus:
        try:
            boxes = [parse_focus_box(b, image.shape[1], image.shape[0]) for b in args.focus]
        except ValueError:
            raise SystemExit('Error: --focus boxes must be "X0,Y0,X1,Y1" (left,top,right,bottom) '
                             'e.g. "0.3,0.1,0.7,0.5"')
        focus = focus_mask(boxes, image.shape[1], image.shape[0])
        logger.info("Focus region: %s px, %.0f%% of the image", boxes, focus.mean() * 100)
    if args.grid_crop is not None:
        crop = _crop_grid_center(image, args.grid_crop)
        image, focus = image[crop], None if focus is None else focus[crop]
    if args.preview:
        crop = _crop_preview(image, args.preview_crop, preview_center)
        image, focus = image[crop], None if focus is None else focus[crop]
    image = np.ascontiguousarray(image)
    if focus is not None and not focus.any():
        logger.warning("The focus region is outside the crop and has no effect")
        focus = None
    focus_weights, focus_sizes, focus_widths = (
        (args.focus_weight, args.focus_min_size_mm, args.focus_min_width_mm) if focus is not None
        else ([1], [args.focus_min_size_mm[0]], [args.focus_min_width_mm[0]])
    )

    # Order the grid so runs sharing a boosted photo / smoothed image / palette are
    # adjacent and the stage cache gets maximal reuse.
    param_grid = list(product(args.saturation, args.contrast, args.brightness, args.smooth, args.colors, focus_weights, args.gc_lambda, args.min_size_mm,
                              args.boundary_sigma, args.min_width_mm, focus_sizes, focus_widths))
    total = len(param_grid)
    t_start = time.time()
    results = []
    stage_cache: dict = {}
    boost = None

    for i, (saturation, contrast, brightness, smooth, color_count, focus_weight, gc_lambda, min_size_mm, boundary_sigma, min_width_mm,
            focus_min_size_mm, focus_min_width_mm) in enumerate(param_grid, 1):
        if (saturation, contrast, brightness) != boost:   # nothing cached for another boost is used again
            stage_cache.clear()
            boost = (saturation, contrast, brightness)
        logger.info("[%d/%d] saturation=%s contrast=%s brightness=%s colors=%d smooth=%s focus_weight=%s gc_lambda=%s min_size_mm=%s boundary_sigma=%s min_width_mm=%s  (%.0fs elapsed)",
                    i, total, saturation, contrast, brightness, color_count, smooth, focus_weight, gc_lambda, min_size_mm, boundary_sigma, min_width_mm, time.time() - t_start)
        stats = run_single_config(
            image=image,
            outdir=args.outdir,
            color_count=int(color_count),
            smooth=float(smooth),
            min_size_mm=float(min_size_mm),
            boundary_sigma=float(boundary_sigma),
            px_per_mm=px_per_mm,
            print_width_cm=print_width_cm,
            min_width_mm=float(min_width_mm),
            spatial_radius=args.spatial_radius,
            work_width=args.work_width,
            skin_boost=args.skin_boost,
            saturation=float(saturation),
            contrast=float(contrast),
            brightness=float(brightness),
            focus=focus,
            focus_weight=float(focus_weight),
            focus_min_size_mm=float(focus_min_size_mm),
            focus_min_width_mm=float(focus_min_width_mm),
            min_palette_delta_e=args.min_palette_delta_e,
            gc_lambda=float(gc_lambda),
            gc_cycles=args.gc_cycles,
            save=args.save,
            debug=args.debug,
            no_cache=args.no_cache,
            label_scale_factor=args.label_scale_factor,
            small_number_mm=args.small_number_mm,
            label_style=args.labels,
            paint_set=args.paint_set,
            border_color=border_color,
            seed=args.seed,
            run_index=i,
            stage_cache=stage_cache,
        )
        results.append(stats)

    elapsed = time.time() - t_start
    logger.info("Grid search complete: %d configuration(s) in %.1fs -> %s", total, elapsed, args.outdir)
    if total > 1:
        logger.info("%-56s %7s %7s %9s %10s %8s %6s", "params", "colours", "regions", "min mm", "median mm", "dE mean", "secs")
        for s in results:
            logger.info("%-56s %7d %7d %9.1f %10.1f %8.1f %6.1f",
                        s["params"], s["colors"], s["regions"], s["region_min_mm"], s["region_median_mm"],
                        s["delta_e_mean"], s["seconds"])
        summary_path = os.path.join(args.outdir, "grid_summary.csv")
        with open(summary_path, "w", newline="") as f:
            # A run loaded from the cache has no palette-merge counts, so take the columns from every run.
            fields = list(dict.fromkeys(key for s in results for key in s))
            writer = csv.DictWriter(f, fieldnames=fields, restval="")
            writer.writeheader()
            writer.writerows(results)
        logger.info("Summary written to %s", summary_path)
    if not args.save:
        logger.info("Tip: re-run with --save to generate the colour sheet, labeled images and SVGs.")


if __name__ == "__main__":
    main()
