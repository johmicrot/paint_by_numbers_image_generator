"""Palette fitting (KMeans in CIELAB) and per-pixel quantisation.

The palette is sorted from darkest to lightest so that paint numbers follow a
sensible order on the colour sheet. An optional skin boost oversamples light
skin tones and seeds the palette with skin anchors, for portraits where the
face deserves more of the colour budget than its pixel count would earn it.
"""

import logging

import numpy as np
from skimage import color
from sklearn.cluster import KMeans, kmeans_plusplus

logger = logging.getLogger(__name__)

# LAB anchor centres that bias the palette toward common light skin tones
_SKIN_ANCHORS_LAB = np.array([
    [80, 15, 15],   # light warm pink
    [75, 10, 20],   # peach
    [85,  5, 10],   # pale ivory
], dtype=np.float32)


def _light_skin_mask(image: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels that look like light/fair skin tones."""
    hsv = color.rgb2hsv(image)
    return (
        (hsv[..., 0] <= 0.12)
        & (hsv[..., 1] >= 0.08) & (hsv[..., 1] <= 0.45)
        & (hsv[..., 2] >= 0.4)
    )


def rgb_to_lab_pixels(image: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 RGB -> (H*W, 3) float32 CIELAB."""
    return color.rgb2lab(image).reshape(-1, 3).astype(np.float32)


def rgb_uint8_to_lab(centers_rgb: np.ndarray) -> np.ndarray:
    """(K, 3) uint8 RGB -> (K, 3) float32 CIELAB."""
    return color.rgb2lab(centers_rgb.reshape(1, -1, 3) / 255.0).reshape(-1, 3).astype(np.float32)


def lab_to_rgb_uint8(centers_lab: np.ndarray) -> np.ndarray:
    """(K, 3) CIELAB -> (K, 3) uint8 RGB."""
    rgb = color.lab2rgb(centers_lab.reshape(1, -1, 3)).reshape(-1, 3) * 255
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def fit_palette(
    image: np.ndarray,
    color_count: int,
    *,
    skin_boost: bool = False,
    max_samples: int = 150_000,
    seed: int = 0,
):
    """Fit a *color_count*-entry palette to *image* with KMeans in CIELAB.

    Returns
    -------
    centers_lab : (K, 3) float32, sorted by lightness (dark -> light)
    centers_rgb : (K, 3) uint8
    """
    lab = rgb_to_lab_pixels(image)
    rng = np.random.default_rng(seed)
    n = lab.shape[0]
    sample = lab[rng.choice(n, min(max_samples, n), replace=False)]

    if skin_boost:
        skin = lab[_light_skin_mask(image).ravel()]
        if skin.shape[0]:
            cap = min(20_000, skin.shape[0])
            skin_sample = skin[rng.choice(skin.shape[0], cap, replace=False)]
            sample = np.vstack([sample] + [skin_sample] * 6)
            logger.info("Skin boost: %d skin pixels oversampled 6x", cap)
        n_anchor = min(len(_SKIN_ANCHORS_LAB), color_count)
        init = _SKIN_ANCHORS_LAB[:n_anchor]
        if color_count > n_anchor:
            extra, _ = kmeans_plusplus(sample, n_clusters=color_count - n_anchor, random_state=seed)
            init = np.vstack([init, extra])
        kmeans = KMeans(n_clusters=color_count, init=init.astype(np.float32), n_init=1, random_state=seed)
    else:
        kmeans = KMeans(n_clusters=color_count, n_init=3, random_state=seed)

    kmeans.fit(sample)
    centers = kmeans.cluster_centers_.astype(np.float32)
    centers = centers[np.argsort(centers[:, 0])]
    return centers, lab_to_rgb_uint8(centers)


def quantize(image: np.ndarray, centers_lab: np.ndarray, chunk: int = 500_000) -> np.ndarray:
    """Assign every pixel of *image* to its nearest palette entry in CIELAB.

    Returns
    -------
    (H, W) int32 palette index map
    """
    lab = rgb_to_lab_pixels(image)
    centers = centers_lab.astype(np.float32)
    c_sq = (centers ** 2).sum(axis=1)
    idx = np.empty(lab.shape[0], dtype=np.int32)
    for start in range(0, lab.shape[0], chunk):
        block = lab[start:start + chunk]
        # |x - c|^2 = |x|^2 - 2 x.c + |c|^2 ; |x|^2 is constant per row so drop it
        dist = c_sq[None, :] - 2.0 * (block @ centers.T)
        idx[start:start + chunk] = dist.argmin(axis=1)
    return idx.reshape(image.shape[:2])
