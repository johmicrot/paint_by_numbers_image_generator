"""Segmentation post-processing: connectivity, thickness, hole filling."""

import numpy as np
import scipy.ndimage as ndi
from scipy.ndimage import label, find_objects, grey_dilation
from skimage.morphology import disk

from paint_by_numbers.utils import Timer


@Timer("enforce_4_connectivity")
def enforce_4_connectivity(segmentation: np.ndarray) -> np.ndarray:
    """Ensure every segment is a single 4-connected component.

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


@Timer("enforce_minimum_thickness")
def enforce_minimum_thickness(labeled_image: np.ndarray, min_thickness: int = 2) -> np.ndarray:
    """Remove thin protrusions via grey dilation.

    Larger / thicker regions naturally overwrite thin ones. Fast because it
    operates on the entire label array in one pass.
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
