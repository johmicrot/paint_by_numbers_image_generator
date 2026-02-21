"""
segmentation.py — Segment merging via connected-component labeling.

Provides a fast alternative to skimage's RAG-based hierarchical merge:
each Felzenszwalb/SLIC region is mapped to a KMeans colour ID and then
all spatially connected regions that share the same colour are merged.
"""

import numpy as np
from scipy.ndimage import label


def perform_rag_merging_fast(
    image: np.ndarray,
    slic_labeled_image: np.ndarray,
    slic_to_kmeans: dict,
) -> np.ndarray:
    """
    Merge adjacent segments that share the same KMeans colour ID using
    connected-component labeling (much faster than skimage's RAG merge).

    Modifies *slic_to_kmeans* in-place to reflect the new segment IDs.

    Parameters
    ----------
    image              : (H, W, 3) uint8 RGB — used only for shape reference
    slic_labeled_image : (H, W) int — Felzenszwalb/SLIC labels
    slic_to_kmeans     : dict mapping segment ID → KMeans cluster ID

    Returns
    -------
    merged : (H, W) int — new contiguous segment label image
    """
    # Build per-pixel KMeans ID image via a lookup table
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

    # Rebuild the segment → KMeans mapping for the new IDs
    flat_merged = merged.ravel()
    flat_mapped = mapped.ravel()
    new_mapping = {
        int(lbl): int(flat_mapped[np.flatnonzero(flat_merged == lbl)[0]])
        for lbl in np.unique(merged)
    }
    slic_to_kmeans.clear()
    slic_to_kmeans.update(new_mapping)

    return merged
