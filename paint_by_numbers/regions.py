"""Region cleanup on a palette-index map.

All functions take and return an (H, W) int32 map whose values are palette
indices. A *region* is a 4-connected component of equal palette index, which
is exactly one area the painter has to fill.
"""

import logging

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import measure

logger = logging.getLogger(__name__)


def smooth_boundaries(idx: np.ndarray, n_colors: int, sigma: float) -> np.ndarray:
    """Round off staircase edges by blurring each colour's indicator map and
    re-assigning every pixel to the colour with the highest blurred value.

    Also removes specks and slivers thinner than roughly *sigma* pixels.
    """
    if sigma <= 0:
        return idx
    best_val = np.full(idx.shape, -1.0, dtype=np.float32)
    best_idx = idx.astype(np.int32, copy=True)
    for k in range(n_colors):
        mask = idx == k
        if not mask.any():
            continue
        blurred = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
        better = blurred > best_val
        best_idx = np.where(better, k, best_idx)
        best_val = np.maximum(best_val, blurred)
    return best_idx


def _thin_parts(idx: np.ndarray, min_width: int) -> np.ndarray:
    """Bool mask of the pixels in region parts narrower than *min_width* px:
    those that a morphological opening of their colour removes."""
    thin = np.zeros(idx.shape, dtype=bool)
    radius = int(min_width) // 2
    if radius < 1:
        return thin
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    for k in np.unique(idx):
        mask = (idx == k).astype(np.uint8)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        thin |= (mask == 1) & (opened == 0)
    return thin


def enforce_min_width(
    idx: np.ndarray, min_width: int, focus: np.ndarray = None, focus_min_width: int = None,
) -> np.ndarray:
    """Remove region parts narrower than *min_width* px.

    Pixels in parts that are too narrow are re-assigned to the nearest
    surviving pixel's colour. Inside the optional *focus* mask the limit is
    *focus_min_width* instead.
    """
    thin = _thin_parts(idx, min_width)
    if focus is not None:
        thin = np.where(focus, _thin_parts(idx, focus_min_width), thin)
    if not thin.any() or thin.all():
        return idx
    nearest = ndi.distance_transform_edt(thin, return_distances=False, return_indices=True)
    return idx[tuple(nearest)]


def label_regions(idx: np.ndarray):
    """4-connected components of equal palette index.

    Returns
    -------
    comp       : (H, W) int32 region ids 0..n-1
    comp_color : (n,) int32 palette index of each region
    areas      : (n,) int64 pixel count of each region
    """
    comp = measure.label(idx, connectivity=1, background=-1).astype(np.int32) - 1
    n = int(comp.max()) + 1
    areas = np.bincount(comp.ravel(), minlength=n)
    comp_color = np.empty(n, dtype=np.int32)
    comp_color[comp.ravel()] = idx.ravel()
    return comp, comp_color, areas


def adjacent_pairs(comp: np.ndarray, n_regions: int) -> np.ndarray:
    """All ordered (a, b) pairs of distinct 4-adjacent region ids, each direction once."""
    parts = []
    for a, b in ((comp[:, :-1], comp[:, 1:]), (comp[:-1, :], comp[1:, :])):
        a, b = a.ravel(), b.ravel()
        m = a != b
        parts.append(np.stack([a[m], b[m]], axis=1))
    pairs = np.vstack(parts).astype(np.int64)
    pairs = np.vstack([pairs, pairs[:, ::-1]])
    keys = np.unique(pairs[:, 0] * n_regions + pairs[:, 1])
    return np.stack([keys // n_regions, keys % n_regions], axis=1).astype(np.int32)


def _too_small(comp, areas, min_area, focus, focus_min_area) -> np.ndarray:
    """(n,) bool: regions below their area limit. A region that lies mostly
    inside *focus* is held to *focus_min_area*, every other to *min_area*."""
    if focus is None:
        return areas < min_area
    inside = np.bincount(comp.ravel(), weights=focus.ravel(), minlength=len(areas))
    return areas < np.where(inside * 2 >= areas, focus_min_area, min_area)


def absorb_small_regions(
    idx: np.ndarray, palette_dist: np.ndarray, min_area: int, max_iter: int = 25,
    focus: np.ndarray = None, focus_min_area: int = None,
) -> np.ndarray:
    """Merge every region smaller than *min_area* px into the adjacent region
    whose palette colour is closest, preferring neighbours that are themselves
    large enough. Repeats until no small region remains.

    palette_dist : (K, K) perceptual distance between palette entries
    focus        : optional (H, W) bool mask; regions lying mostly inside it
                   only need *focus_min_area* px
    """
    idx = idx.astype(np.int32, copy=False)
    if focus is None and min_area <= 1:
        return idx
    for it in range(max_iter):
        comp, comp_color, areas = label_regions(idx)
        small = _too_small(comp, areas, min_area, focus, focus_min_area)
        n_small = int(small.sum())
        if n_small == 0:
            logger.debug("absorb_small_regions: converged after %d iteration(s)", it)
            return idx

        pairs = adjacent_pairs(comp, len(areas))
        src, dst = pairs[:, 0], pairs[:, 1]
        keep = small[src]
        src, dst = src[keep], dst[keep]
        if src.size == 0:
            break

        dist = palette_dist[comp_color[src], comp_color[dst]].astype(np.float64)
        dist = dist + np.where(small[dst], 1000.0, 0.0)
        order = np.lexsort((dist, src))
        src, dst = src[order], dst[order]
        first = np.r_[True, src[1:] != src[:-1]]

        lut = np.arange(len(areas), dtype=np.int32)
        lut[src[first]] = dst[first]
        idx = comp_color[lut][comp]
        logger.debug("absorb_small_regions: iteration %d merged %d small regions", it + 1, n_small)

    comp, _, areas = label_regions(idx)
    left = int(_too_small(comp, areas, min_area, focus, focus_min_area).sum())
    if left:
        logger.warning("absorb_small_regions: %d region(s) still below the minimum area after %d iterations",
                       left, max_iter)
    return idx
