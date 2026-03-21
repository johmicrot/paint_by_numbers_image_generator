"""CLI entry point for the Paint-by-Numbers grid search."""

import argparse
import logging
from itertools import product

import numpy as np
from scipy.ndimage import zoom
from skimage import io

from paint_by_numbers.pipeline import run_single_config

logger = logging.getLogger(__name__)


def _crop_preview(image: np.ndarray, crop_fraction: float, center_xy: tuple[float, float]) -> np.ndarray:
    """Crop a square region from *image* for fast preview runs.

    Parameters
    ----------
    image : (H, W, 3) or (H, W) array
    crop_fraction : fraction of image *area* to keep (0.2 = 20%)
    center_xy : (cx, cy) as fractions of width/height (0-1)

    Returns
    -------
    Cropped array.
    """
    import math
    h, w = image.shape[:2]
    cx_frac, cy_frac = center_xy

    # Side length: sqrt(fraction) * min(h, w) gives roughly `fraction` of the area
    side = int(math.sqrt(crop_fraction) * min(h, w))
    side = max(side, 1)

    # Center pixel
    cx = int(cx_frac * w)
    cy = int(cy_frac * h)

    # Clamp so the crop stays within bounds
    x0 = max(0, min(cx - side // 2, w - side))
    y0 = max(0, min(cy - side // 2, h - side))
    x1 = x0 + side
    y1 = y0 + side

    logger.info(
        "Preview crop: %d x %d region at (%d, %d) -- %.0f%% of %d x %d",
        side, side, x0, y0, crop_fraction * 100, w, h,
    )
    return image[y0:y1, x0:x1]


def parse_arguments():
    p = argparse.ArgumentParser(description="Paint-by-Numbers image generator")

    p.add_argument("--input", default="images/input.jpg",
                   help="Path to the source image.")
    p.add_argument("--outdir", default="results/GS1-zoom-{current_zoom}",
                   help="Output directory template. '{current_zoom}' is replaced per zoom level.")

    # --- Grid-search parameters (all accept one or more values) ---
    p.add_argument("--prezoom", type=float, nargs="+", default=[3],
                   help="Pre-zoom factor(s) applied to the image before segmentation.")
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
    p.add_argument("--save", action="store_true",
                   help="Save intermediate files (simplified image, .npy arrays, palette, labels).")
    p.add_argument("--debug", action="store_true",
                   help="Enable verbose debug output.")

    # --- Preview mode (fast grid search on a crop) ---
    p.add_argument("--preview", action="store_true",
                   help="Crop a small region of the image before processing. "
                        "Much faster for parameter tuning.")
    p.add_argument("--preview_crop", type=float, default=0.2,
                   help="Fraction of the image area to keep in preview mode (default: 0.2). "
                        "The crop is square with side = sqrt(fraction) * min(H,W).")
    p.add_argument("--preview_center", default="0.5,0.33",
                   help="Center of the preview crop as 'X,Y' fractions (default: '0.5,0.33' = "
                        "center-top third). 0,0 is top-left; 1,1 is bottom-right.")

    return p.parse_args()


def main():
    args = parse_arguments()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Validate border colour early
    try:
        border_color = np.array([int(c) for c in args.border.split(",")], dtype=np.uint8)
        if border_color.size != 3:
            raise ValueError
    except ValueError:
        raise SystemExit('Error: --border must be "R,G,B" e.g. "50,50,50"')

    # Parse preview center
    preview_center = None
    if args.preview:
        try:
            parts = [float(v) for v in args.preview_center.split(",")]
            if len(parts) != 2:
                raise ValueError
            preview_center = (parts[0], parts[1])
        except ValueError:
            raise SystemExit('Error: --preview_center must be "X,Y" e.g. "0.5,0.33"')

    param_grid = product(
        args.colors,
        args.scale,
        args.sigma_values,
        args.threshold,
        args.min_size_factor,
        args.prezoom,
    )

    for color_count, scale, sigma, threshold, minsizefactor, prezoom in param_grid:
        current_outdir = args.outdir.replace("{current_zoom}", str(float(prezoom)))

        image = io.imread(args.input)
        if prezoom != 1.0:
            zoom_factors = (prezoom, prezoom, 1) if image.ndim == 3 else (prezoom, prezoom)
            image = zoom(image, zoom_factors, order=3)

        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        if args.preview:
            image = _crop_preview(image, args.preview_crop, preview_center)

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

    logger.info("Grid search complete.")


if __name__ == "__main__":
    main()
