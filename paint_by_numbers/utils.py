"""Shared utilities: formatting, colour averaging, segment-to-kmeans mapping."""

import time
import logging
from contextlib import ContextDecorator

import numpy as np

logger = logging.getLogger(__name__)


class Timer(ContextDecorator):
    """Context manager / decorator that logs elapsed time for a named step."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.start = time.perf_counter()
        logger.info("[START] %s...", self.name)
        return self

    def __exit__(self, exc_type, exc, tb):
        elapsed = time.perf_counter() - self.start
        logger.info("[DONE]  %s (%.4fs)", self.name, elapsed)


def format_param(value) -> str:
    """Convert a numeric parameter to a filename-safe string (dots -> 'p')."""
    if isinstance(value, float):
        return str(value).replace(".", "p")
    if isinstance(value, (list, np.ndarray)):
        return "-".join(map(str, value))
    return str(value)


def fast_label_avg_image(labels: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Replace every pixel with the mean RGB colour of its segment.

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
    counts[counts == 0] = 1.0

    sums = np.stack([
        np.bincount(flat_labels, weights=flat_img[:, c], minlength=n)
        for c in range(3)
    ], axis=1)

    means = np.clip(sums / counts[:, None], 0, 255).astype(np.uint8)
    return means[flat_labels].reshape(h, w, 3)


@Timer("map_kmeans_to_slic")
def map_kmeans_to_slic(slic_label_image: np.ndarray, kmeans_labels: np.ndarray):
    """Map each segment to its most common KMeans label.

    Returns
    -------
    slic_to_kmeans : dict[int, int]
    kmeans_labels_2d : (H, W) int array
    """
    k = kmeans_labels.ravel()
    s = slic_label_image.ravel()

    n_slic = int(s.max()) + 1
    n_km = int(k.max()) + 1

    counts = np.bincount(s.astype(np.int64) * n_km + k, minlength=n_slic * n_km)
    modes = np.argmax(counts.reshape(n_slic, n_km), axis=1)

    slic_to_kmeans = {int(seg): int(modes[seg]) for seg in np.unique(s)}
    return slic_to_kmeans, k.reshape(slic_label_image.shape)
