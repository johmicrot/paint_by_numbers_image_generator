"""
main.py — CLI entry point for the Paint-by-Numbers grid search.

Loops over all combinations of the supplied parameter lists, loading and
(optionally) zooming the input image once per zoom level, then delegates
each configuration to run_single_config() in runner.py.
"""

import argparse
from itertools import product

import numpy as np
from scipy.ndimage import zoom
from skimage import io

from runner import run_single_config


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_arguments():
    p = argparse.ArgumentParser(description="Paint-by-Numbers image generator")

    p.add_argument("--input", default="images/weddingdraw_c4_sat_blur-2.jpg",
                   help="Path to the source image.")
    p.add_argument("--outdir", default="results-try4/GS1-zoom-{current_zoom}",
                   help="Output directory template. '{current_zoom}' is replaced per zoom level.")

    # --- Grid-search parameters (all accept one or more values) ---
    p.add_argument("--prezoom", type=float, nargs="+", default=[3],
                   help="Pre-zoom factor(s) applied to the image before segmentation. "
                        "Higher values increase resolution and detail.")
    p.add_argument("--scale", type=float, nargs="+", default=[5],
                   help="Felzenszwalb scale parameter(s). Higher = larger / fewer segments.")
    p.add_argument("--sigma_values", type=float, nargs="+", default=[0, 1.0, 2],
                   help="Gaussian smoothing sigma(s) applied before segmentation.")
    p.add_argument("--threshold", type=float, nargs="+", default=[1, 10],
                   help="RAG merge threshold(s). Higher = more aggressive region merging.")
    p.add_argument("--min_size_factor", type=float, nargs="+", default=[0.000001, 10, 100],
                   help="Minimum segment size. Values < 1 are treated as a fraction of total "
                        "image pixels; values >= 1 are absolute pixel counts.")
    p.add_argument("--colors", type=int, nargs="+", default=[50],
                   help="Number of KMeans colour clusters.")

    # --- Single-value parameters ---
    p.add_argument("--min_thickness", type=int, default=3,
                   help="Minimum segment thickness in pixels.")
    p.add_argument("--label_scale_factor", type=float, default=2,
                   help="Upscale factor applied when rendering the labeled output image.")
    p.add_argument("--border", default="50,50,50",
                   help="RGB border colour between segments, e.g. '50,50,50'.")
    p.add_argument("--save", type=bool, default=False,
                   help="Save intermediate files (simplified image, .npy arrays, palette, labels). "
                        "When False, only the KMeans preview PNG is written.")
    p.add_argument("--debug", type=bool, default=False,
                   help="Enable verbose debug output.")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_arguments()

    # Validate border colour early so we fail fast
    try:
        border_color = np.array([int(c) for c in args.border.split(",")], dtype=np.uint8)
        if border_color.size != 3:
            raise ValueError
    except ValueError:
        raise SystemExit('Error: --border must be "R,G,B" e.g. "50,50,50"')

    param_grid = product(
        args.colors,
        args.scale,
        args.sigma_values,
        args.threshold,
        args.min_size_factor,
        args.prezoom,
    )

    for color_count, scale, sigma, threshold, minsizefactor, prezoom in param_grid:
        # Resolve output directory (zoom embedded in path for easy browsing)
        current_outdir = args.outdir.replace("{current_zoom}", str(float(prezoom)))

        # Load + optionally zoom the image
        image = io.imread(args.input)
        if prezoom != 1.0:
            zoom_factors = (prezoom, prezoom, 1) if image.ndim == 3 else (prezoom, prezoom)
            image = zoom(image, zoom_factors, order=3)

        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        run_single_config(
            image=image,
            outdir=current_outdir,
            scale=float(scale),
            prezoom=float(prezoom),
            sigma=float(sigma),
            color_count=int(color_count),
            threshold=float(threshold),
            args=args,
            minsizefactor=float(minsizefactor),
        )

    print("Grid search complete.")


if __name__ == "__main__":
    main()
