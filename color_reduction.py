"""
color_reduction.py — KMeans-based colour palette reduction.

Reduces an RGB image to *color_count* representative colours using
MiniBatchKMeans in LAB colour space.  Light skin tones are over-sampled
during training so they receive dedicated cluster centres.
"""

import numpy as np
from sklearn.cluster import MiniBatchKMeans, kmeans_plusplus
from skimage import color


# ---------------------------------------------------------------------------
# Skin-tone helpers
# ---------------------------------------------------------------------------

def _get_light_skin_mask(image: np.ndarray) -> np.ndarray:
    """
    Boolean mask of pixels that look like light/fair skin tones.

    Hue  : 0–0.12   (red → orange-yellow)
    Sat  : 0.08–0.45 (low saturation → lighter skin)
    Value: >= 0.4    (reasonable brightness)
    """
    hsv = color.rgb2hsv(image)
    return (
        (hsv[..., 0] <= 0.12) &
        (hsv[..., 1] >= 0.08) & (hsv[..., 1] <= 0.45) &
        (hsv[..., 2] >= 0.4)
    )


# LAB anchor centres that bias the palette toward common skin tones
_SKIN_ANCHORS_LAB = np.array([
    [80, 15, 15],   # light warm pink
    [75, 10, 20],   # peach
    [85,  5, 10],   # pale ivory
], dtype=np.float32)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def reduce_colors_kmeans(image: np.ndarray, color_count: int):
    """
    Quantise *image* to *color_count* colours using MiniBatchKMeans in LAB space.

    Skin tones are oversampled 6× in the training data and seeded via
    fixed LAB anchor centres so that light skin always gets dedicated clusters.

    Parameters
    ----------
    image       : (H, W, 3) uint8 RGB array
    color_count : number of output colours

    Returns
    -------
    kmeans_image  : (H, W, 3) uint8 — image recoloured with cluster centres
    centers_rgb   : (color_count, 3) uint8 — palette colours
    kmeans_labels : (H * W,) int64 — per-pixel cluster index
    """
    lab_image = color.rgb2lab(image)
    all_pixels = lab_image.reshape(-1, 3)

    # --- Training set: random subsample + oversampled skin pixels ---
    max_samples = 150_000
    n = all_pixels.shape[0]
    rng_idx = np.random.choice(n, min(max_samples, n), replace=False)
    training = all_pixels[rng_idx]

    skin_pixels = all_pixels[_get_light_skin_mask(image).ravel()]
    if skin_pixels.shape[0] > 0:
        cap = min(20_000, skin_pixels.shape[0])
        skin_sample = skin_pixels[np.random.choice(skin_pixels.shape[0], cap, replace=False)]
        # Repeat 6× so skin tones cannot be outvoted during clustering
        training = np.vstack([training] + [skin_sample] * 6)

    # --- Initial cluster centres: skin anchors + kmeans++ for the rest ---
    n_anchors = min(len(_SKIN_ANCHORS_LAB), color_count)
    anchors = _SKIN_ANCHORS_LAB[:n_anchors]

    if color_count > n_anchors:
        extra, _ = kmeans_plusplus(
            training.astype(np.float32),
            n_clusters=color_count - n_anchors,
            random_state=42,
        )
        init_centers = np.vstack([anchors, extra]).astype(np.float32)
    else:
        init_centers = anchors.astype(np.float32)

    # --- Fit ---
    kmeans = MiniBatchKMeans(
        n_clusters=color_count,
        init=init_centers,
        n_init=1,          # custom init centres, no need to restart
        batch_size=2048,
        random_state=42,
    )
    kmeans.fit(training.astype(np.float32))

    # --- Assign all pixels ---
    kmeans_labels = kmeans.predict(all_pixels.astype(np.float32)).astype(np.int64)
    centers_rgb = (
        color.lab2rgb(kmeans.cluster_centers_.reshape(1, -1, 3)).reshape(-1, 3) * 255
    )
    centers_rgb = np.clip(centers_rgb, 0, 255).astype(np.uint8)

    kmeans_image = centers_rgb[kmeans_labels].reshape(image.shape)
    return kmeans_image, centers_rgb, kmeans_labels
