"""Felzenszwalb segmentation and connected-component merging."""

import logging

import numpy as np
from scipy.ndimage import label
from skimage.segmentation import felzenszwalb

from paint_by_numbers.utils import Timer

logger = logging.getLogger(__name__)


@Timer("felzenszwalb_segmentation")
def felzenszwalb_segment(*, scale, image, sigma, minsizefactor, prezoom=1.0):
    """Run Felzenszwalb segmentation on *image*.

    minsizefactor:
      < 1.0  -> treated as a fraction of total image pixels
      >= 1.0 -> treated as an absolute pixel count

    prezoom scales minsizefactor so the effective minimum segment area
    stays consistent across zoom levels.
    """
    h, w = image.shape[:2]
    total_pixels = h * w
    adjusted = minsizefactor * (prezoom ** 2)

    if adjusted < 1.0:
        actual_min_size = max(1, int(total_pixels * adjusted))
        logger.info(
            "[Shape] %dx%d px | min_size_factor %s -> adjusted %.6f -> %d px",
            w, h, minsizefactor, adjusted, actual_min_size,
        )
    else:
        actual_min_size = max(1, int(adjusted))
        logger.info(
            "[Shape] %dx%d px | min_size_factor %s (absolute) -> %d px",
            w, h, minsizefactor, actual_min_size,
        )

    return felzenszwalb(image, scale=scale, sigma=sigma, min_size=actual_min_size)


def perform_rag_merging_fast(
    image: np.ndarray,
    slic_labeled_image: np.ndarray,
    slic_to_kmeans: dict,
) -> np.ndarray:
    """Merge adjacent segments sharing the same KMeans colour ID.

    Uses connected-component labeling (much faster than skimage RAG merge).
    Modifies *slic_to_kmeans* in-place to reflect the new segment IDs.

    Returns
    -------
    merged : (H, W) int32 -- new contiguous segment label image
    """
    max_seg = int(slic_labeled_image.max())
    lut = np.empty(max_seg + 1, dtype=np.int32)
    for seg, km in slic_to_kmeans.items():
        lut[int(seg)] = int(km)
    mapped = lut[slic_labeled_image]

    structure = np.ones((3, 3), dtype=np.int8)  # 8-connected
    out = np.zeros_like(mapped, dtype=np.int32)
    next_id = 1

    for k in np.unique(mapped):
        mask = mapped == k
        cc, n = label(mask, structure=structure)
        if n == 0:
            continue
        cc_nonzero = cc > 0
        out[cc_nonzero] = cc[cc_nonzero] + (next_id - 1)
        next_id += n

    # Remap to contiguous 0..N-1
    unique = np.unique(out)
    remap = {old: new for new, old in enumerate(unique)}
    merged = np.vectorize(remap.get)(out).astype(np.int32)

    slic_labeled_image[:] = merged

    flat_merged = merged.ravel()
    flat_mapped = mapped.ravel()
    new_mapping = {
        int(lbl): int(flat_mapped[np.flatnonzero(flat_merged == lbl)[0]])
        for lbl in np.unique(merged)
    }
    slic_to_kmeans.clear()
    slic_to_kmeans.update(new_mapping)

    return merged
