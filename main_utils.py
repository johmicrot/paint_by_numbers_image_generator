"""
main_utils.py — Shared utilities for the Paint-by-Numbers pipeline.

Contains:
  - Logging helpers (Timer, LOG_PREFIX)
  - Segmentation helpers (make_shapes, enforce_4_connectivity,
    enforce_minimum_thickness_fastest, fill_segmentation_holes)
  - Color / label helpers (fast_label_avg_image, map_kmeans_to_slic)
  - Filename formatting (format_param)
"""

import time
from contextlib import ContextDecorator

import numpy as np
import scipy.ndimage as ndi
from scipy.ndimage import label, find_objects, grey_dilation, grey_erosion
from skimage.morphology import disk, square, erosion, dilation
from skimage.segmentation import felzenszwalb


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_PREFIX = ""


def set_log_prefix(prefix: str) -> None:
    global LOG_PREFIX
    LOG_PREFIX = prefix


class Timer(ContextDecorator):
    """Context manager / decorator that logs elapsed time for a named step."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.start = time.perf_counter()
        print(f"{LOG_PREFIX}[START] {self.name}...")
        return self

    def __exit__(self, exc_type, exc, tb):
        elapsed = time.perf_counter() - self.start
        print(f"{LOG_PREFIX}[DONE]  {self.name} ({elapsed:.4f}s)")


# ---------------------------------------------------------------------------
# Filename helpers
# ---------------------------------------------------------------------------

def format_param(value) -> str:
    """Convert a numeric parameter to a filename-safe string (dots → 'p')."""
    if isinstance(value, float):
        return str(value).replace(".", "p")
    if isinstance(value, (list, np.ndarray)):
        return "-".join(map(str, value))
    return str(value)


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

@Timer("make_shapes")
def make_shapes(*, segment_count, image, sigma, minsizefactor, prezoom=1.0):
    """
    Run Felzenszwalb segmentation on *image*.

    minsizefactor:
      < 1.0  → treated as a fraction of total image pixels
      >= 1.0 → treated as an absolute pixel count

    prezoom is used to scale minsizefactor so that the effective minimum
    segment area stays consistent across zoom levels.
    """
    h, w = image.shape[:2]
    total_pixels = h * w
    adjusted = minsizefactor * (prezoom ** 2)

    if adjusted < 1.0:
        actual_min_size = max(1, int(total_pixels * adjusted))
        print(f"\t[Shape] {w}x{h} px | min_size_factor {minsizefactor} "
              f"→ adjusted {adjusted:.6f} → {actual_min_size} px")
    else:
        actual_min_size = max(1, int(adjusted))
        print(f"\t[Shape] {w}x{h} px | min_size_factor {minsizefactor} "
              f"(absolute) → {actual_min_size} px")

    return felzenszwalb(image, scale=segment_count, sigma=sigma, min_size=actual_min_size)


@Timer("enforce_4_connectivity")
def enforce_4_connectivity(segmentation: np.ndarray) -> np.ndarray:
    """
    Ensure every segment is a single 4-connected component.
    Disconnected fragments are zeroed out so they can be absorbed later.
    """
    result = segmentation.copy()
    structure = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]

    objs = find_objects(segmentation, max_label=int(segmentation.max()))
    for seg_val in np.unique(segmentation):
        if seg_val == 0:
            continue
        sl = objs[seg_val - 1]
        if sl is None:
            continue

        sub = segmentation[sl]
        mask = sub == seg_val
        labeled_mask, n_cc = label(mask, structure=structure)
        if n_cc > 1:
            counts = np.bincount(labeled_mask.ravel())
            main_cc = np.argmax(counts[1:]) + 1
            result[sl][mask & (labeled_mask != main_cc)] = 0

    return result


@Timer("enforce_minimum_thickness_fastest")
def enforce_minimum_thickness_fastest(labeled_image: np.ndarray, min_thickness: int = 2) -> np.ndarray:
    """
    Remove thin protrusions via grey dilation.

    Larger / thicker regions naturally overwrite thin ones.  Fast because it
    operates on the entire label array in one pass with no per-segment loops.
    """
    if min_thickness < 1:
        return labeled_image
    radius = max(1, (min_thickness + 1) // 2)
    return grey_dilation(labeled_image, footprint=disk(radius))


@Timer("fill_segmentation_holes")
def fill_segmentation_holes(segmentation: np.ndarray) -> np.ndarray:
    """Fill zero-valued holes via nearest-neighbour interpolation."""
    mask = segmentation == 0
    if mask.any():
        indices = ndi.distance_transform_edt(mask, return_distances=False, return_indices=True)
        segmentation = segmentation[tuple(indices)]
    return segmentation


# ---------------------------------------------------------------------------
# Color / label helpers
# ---------------------------------------------------------------------------

def fast_label_avg_image(labels: np.ndarray, image: np.ndarray) -> np.ndarray:
    """
    Replace every pixel with the mean RGB colour of its segment.

    Parameters
    ----------
    labels : (H, W) int array
    image  : (H, W, 3) uint8 array

    Returns
    -------
    (H, W, 3) uint8 array
    """
    h, w = labels.shape
    flat_labels = labels.ravel().astype(np.int64)
    flat_img = image.reshape(-1, 3).astype(np.float32)

    n = int(flat_labels.max()) + 1
    counts = np.bincount(flat_labels, minlength=n).astype(np.float32)
    counts[counts == 0] = 1.0  # avoid division by zero

    sums = np.stack([
        np.bincount(flat_labels, weights=flat_img[:, c], minlength=n)
        for c in range(3)
    ], axis=1)

    means = np.clip(sums / counts[:, None], 0, 255).astype(np.uint8)
    return means[flat_labels].reshape(h, w, 3)


@Timer("map_kmeans_to_slic")
def map_kmeans_to_slic(slic_label_image: np.ndarray, kmeans_labels: np.ndarray):
    """
    Map each Felzenszwalb/SLIC segment to the most common KMeans label inside it.

    Returns
    -------
    slic_to_kmeans : dict[int, int]
    kmeans_labels_2d : (H, W) int array  (reshaped from flat input)
    """
    k = kmeans_labels.ravel()
    s = slic_label_image.ravel()

    n_slic = int(s.max()) + 1
    n_km = int(k.max()) + 1

    counts = np.bincount(s.astype(np.int64) * n_km + k, minlength=n_slic * n_km)
    modes = np.argmax(counts.reshape(n_slic, n_km), axis=1)

    slic_to_kmeans = {int(seg): int(modes[seg]) for seg in np.unique(s)}
    return slic_to_kmeans, k.reshape(slic_label_image.shape)
