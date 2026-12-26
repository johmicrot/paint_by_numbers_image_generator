"""Palette fitting (KMeans in CIELAB) and per-pixel quantisation.

The palette is sorted from darkest to lightest so that paint numbers follow a
sensible order on the colour sheet. An optional skin boost oversamples light
skin tones and seeds the palette with skin anchors, for portraits where the
face deserves more of the colour budget than its pixel count would earn it.

After fitting, any two palette entries closer than a minimum CIEDE2000
distance are merged, because a painter cannot tell them apart, and each freed
slot is re-spent by splitting the cluster with the largest colour error. If
the image genuinely has fewer distinguishable colours than requested the
palette ends up shorter rather than padded with near-duplicates.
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


def pairwise_delta_e(centers_lab: np.ndarray) -> np.ndarray:
    """(K, K) CIEDE2000 distance between every pair of palette entries (diagonal 0)."""
    k = len(centers_lab)
    a = np.repeat(centers_lab[:, None, :], k, axis=1)
    b = np.repeat(centers_lab[None, :, :], k, axis=0)
    return color.deltaE_ciede2000(a, b).astype(np.float32)


def _nearest_center(sample: np.ndarray, centers: np.ndarray) -> np.ndarray:
    c_sq = (centers ** 2).sum(axis=1)
    return (c_sq[None, :] - 2.0 * (sample @ centers.T)).argmin(axis=1)


def _weighted_merge(centers, counts, a, b):
    w = counts[a] + counts[b]
    if w <= 0:
        return (centers[a] + centers[b]) / 2.0
    return (centers[a] * counts[a] + centers[b] * counts[b]) / w


def _delta_e_to(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """(n, K) CIEDE2000 from each point to each centre."""
    n, k = len(points), len(centers)
    return color.deltaE_ciede2000(np.repeat(points[:, None, :], k, axis=1),
                                  np.repeat(centers[None, :, :], n, axis=0))


def _respend_candidates(sample, centers, labels, n_new, min_delta_e, bin_size=5.0):
    """Pick up to *n_new* new centres from the colour bins carrying the most
    error mass, each at least *min_delta_e* from every existing centre and
    from each other."""
    if n_new <= 0:
        return []
    err = ((sample - centers[labels]) ** 2).sum(axis=1)
    keys, inv = np.unique(np.floor(sample / bin_size).astype(np.int32), axis=0, return_inverse=True)
    inv = inv.ravel()
    bin_err = np.bincount(inv, weights=err, minlength=len(keys))
    bin_cnt = np.bincount(inv, minlength=len(keys)).astype(np.float32)
    bin_mean = np.stack([np.bincount(inv, weights=sample[:, c], minlength=len(keys)) for c in range(3)], axis=1)
    bin_mean = (bin_mean / np.maximum(bin_cnt, 1)[:, None]).astype(np.float32)

    order = np.argsort(-bin_err)[:200]
    cand = bin_mean[order]
    far = _delta_e_to(cand, centers).min(axis=1) >= min_delta_e
    chosen = []
    for c, ok in zip(cand, far):
        if not ok:
            continue
        if chosen and _delta_e_to(c[None], np.array(chosen)).min() < min_delta_e:
            continue
        chosen.append(c)
        if len(chosen) == n_new:
            break
    return chosen


def enforce_palette_separation(
    sample: np.ndarray, centers: np.ndarray, min_delta_e: float, seed: int = 0, max_rounds: int = 10,
):
    """Merge palette entries closer than *min_delta_e* (CIEDE2000) and re-spend
    each freed slot on the colour region with the most remaining error that is
    far enough from every existing entry.

    Returns
    -------
    centers : (K', 3) float32 with every pair at least min_delta_e apart
    merges  : number of merges whose slot was re-spent
    dropped : number of merges that shrank the palette instead
    """
    centers = centers.astype(np.float32).copy()
    merges = dropped = 0

    for _ in range(max_rounds):
        k = len(centers)
        dist = pairwise_delta_e(centers)
        iu = np.triu_indices(k, 1)
        close = sorted((dist[a, b], a, b) for a, b in zip(*iu) if dist[a, b] < min_delta_e)
        if not close:
            break
        used, pairs = set(), []
        for _, a, b in close:
            if a in used or b in used:
                continue
            pairs.append((a, b))
            used.update((a, b))

        labels = _nearest_center(sample, centers)
        counts = np.bincount(labels, minlength=k).astype(np.float32)
        kept = [centers[i] for i in range(k) if i not in used]
        merged = [_weighted_merge(centers, counts, a, b) for a, b in pairs]
        base = np.vstack(kept + merged).astype(np.float32)

        labels = _nearest_center(sample, base)
        new = _respend_candidates(sample, base, labels, len(pairs), min_delta_e)
        merges += len(new)
        dropped += len(pairs) - len(new)
        centers = np.vstack([base] + [np.array(new, dtype=np.float32)] if new else [base]).astype(np.float32)
        centers = KMeans(n_clusters=len(centers), init=centers, n_init=1, max_iter=5,
                         random_state=seed).fit(sample).cluster_centers_.astype(np.float32)

    # Guarantee the separation: merge whatever is still too close without re-spending.
    while len(centers) > 1:
        dist = pairwise_delta_e(centers)
        np.fill_diagonal(dist, np.inf)
        a, b = np.unravel_index(int(dist.argmin()), dist.shape)
        if dist[a, b] >= min_delta_e:
            break
        labels = _nearest_center(sample, centers)
        counts = np.bincount(labels, minlength=len(centers)).astype(np.float32)
        merged = _weighted_merge(centers, counts, a, b)
        centers = np.vstack([np.delete(centers, [a, b], axis=0), merged[None]]).astype(np.float32)
        dropped += 1

    return centers, merges, dropped


def fit_palette(
    image: np.ndarray,
    color_count: int,
    *,
    skin_boost: bool = False,
    pixel_weights: np.ndarray = None,
    min_delta_e: float = 4.0,
    max_samples: int = 150_000,
    seed: int = 0,
):
    """Fit a palette of up to *color_count* entries to *image* with KMeans in CIELAB.

    *pixel_weights* (optional, (H, W)) sets how much each pixel counts: the fit
    runs on a random sample, and a pixel is drawn in proportion to its weight, so
    the clusters, the merges and the re-spent slots all follow the weights.

    Returns
    -------
    centers_lab : (K, 3) float32, sorted by lightness (dark -> light)
    centers_rgb : (K, 3) uint8
    info        : dict with palette_merges / palette_dropped counts
    """
    lab = rgb_to_lab_pixels(image)
    rng = np.random.default_rng(seed)
    n = lab.shape[0]
    if pixel_weights is None:
        sample = lab[rng.choice(n, min(max_samples, n), replace=False)]
    else:
        p = pixel_weights.ravel().astype(np.float64)
        sample = lab[rng.choice(n, min(max_samples, n), replace=True, p=p / p.sum())]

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

    info = {"palette_merges": 0, "palette_dropped": 0, "raw_centers_lab": None}
    if min_delta_e > 0:
        raw = centers[np.argsort(centers[:, 0])].copy()
        centers, merges, dropped = enforce_palette_separation(sample, centers, min_delta_e, seed=seed)
        info = {"palette_merges": int(merges), "palette_dropped": int(dropped),
                "raw_centers_lab": raw if (merges or dropped) else None}
        if merges or dropped:
            logger.info("Palette separation (min delta E %.1f): %d merged and re-spent, %d dropped -> %d colours",
                        min_delta_e, merges, dropped, len(centers))

    centers = centers[np.argsort(centers[:, 0])]
    return centers, lab_to_rgb_uint8(centers), info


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
