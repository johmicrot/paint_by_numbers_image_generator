"""
runner.py — End-to-end pipeline for a single parameter configuration.

Orchestrates:
  1. Felzenszwalb segmentation  (make_shapes)
  2. Per-segment average colour  (fast_label_avg_image)
  3. KMeans colour reduction     (reduce_colors_kmeans)
  4. Segmentation post-processing (thickness / 4-connectivity / hole fill)
  5. Segment merging by shared KMeans ID  (merge_segments_by_kmeans_adjacency)
  6. Colour palette + labeled output
"""

import os
import shutil
import time
import logging

import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw
from skimage.segmentation import find_boundaries

from segmentation import perform_rag_merging_fast
from color_reduction import reduce_colors_kmeans
from palette import create_color_palette
from labeling import create_labeled_image
from main_utils import (
    LOG_PREFIX,
    format_param,
    make_shapes,
    enforce_4_connectivity,
    enforce_minimum_thickness_fastest,
    fill_segmentation_holes,
    fast_label_avg_image,
    map_kmeans_to_slic,
    set_log_prefix,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global run counter (cosmetic console output only)
# ---------------------------------------------------------------------------
_RUN_INDEX = 0


def _log(msg: str, extra_tabs: int = 0) -> None:
    prefix = LOG_PREFIX + "\t" * extra_tabs
    print(f"{prefix}{msg}")


# ---------------------------------------------------------------------------
# Grid overlay (used to preview 1 cm grid on the canvas)
# ---------------------------------------------------------------------------

def draw_cm_grid_overlay(img_array: np.ndarray, cols: int = 70, rows: int = 100, line_width: int = 1) -> np.ndarray:
    """Overlay a centimetre grid on *img_array* and return the result as uint8 RGB."""
    img = Image.fromarray(img_array.astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    for i in range(cols + 1):
        x = round(i * w / cols)
        draw.line([(x, 0), (x, h)], fill=(255, 255, 255), width=line_width)
    for j in range(rows + 1):
        y = round(j * h / rows)
        draw.line([(0, y), (w, y)], fill=(255, 255, 255), width=line_width)

    return np.array(img)


# ---------------------------------------------------------------------------
# Compare-view helpers
# ---------------------------------------------------------------------------

def _copy_to_compare_views(
    *,
    base_outdir: str,
    prezoom: float,
    scale: float,
    sigma: float,
    threshold: float,
    color_count: int,
    minsizefactor: float,
    filename: str,
    src_path: str,
) -> None:
    """
    Copy *src_path* into one flat folder per swept parameter so it is easy to
    compare how changing a single parameter affects the output.
    """
    compare_dirs = [
        os.path.join(base_outdir, f"zoom{format_param(prezoom)}"),
        os.path.join(base_outdir, f"scale{format_param(scale)}"),
        os.path.join(base_outdir, f"sigma{format_param(sigma)}"),
        os.path.join(base_outdir, f"threshold{format_param(threshold)}"),
        os.path.join(base_outdir, f"colors{int(color_count)}"),
        os.path.join(base_outdir, f"msf{format_param(minsizefactor)}"),
    ]
    for d in compare_dirs:
        os.makedirs(d, exist_ok=True)
        try:
            shutil.copy2(src_path, os.path.join(d, filename))
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Segment merging (Union-Find on adjacent same-KMeans segments)
# ---------------------------------------------------------------------------

class _UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n, dtype=np.int32)
        self.rank = np.zeros(n, dtype=np.int8)

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]  # path compression
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def _adjacent_pairs_4conn(lbl: np.ndarray) -> np.ndarray:
    """Return all unique 4-connected adjacent label pairs in *lbl*."""
    pairs = []
    for a, b in [(lbl[:, :-1], lbl[:, 1:]), (lbl[:-1, :], lbl[1:, :])]:
        a, b = a.ravel(), b.ravel()
        mask = a != b
        pairs.append(np.stack([a[mask], b[mask]], axis=1))

    pairs = np.vstack(pairs).astype(np.int32)
    lo, hi = np.minimum(pairs[:, 0], pairs[:, 1]), np.maximum(pairs[:, 0], pairs[:, 1])
    return np.unique(np.stack([lo, hi], axis=1), axis=0)


def merge_segments_by_kmeans_adjacency(
    slic_labeled_image: np.ndarray,
    slic_to_kmeans: dict,
) -> np.ndarray:
    """
    Merge adjacent segments that share the same KMeans colour ID.

    Updates *slic_to_kmeans* in-place and returns the new label image
    (contiguous IDs starting at 0).
    """
    lbl = slic_labeled_image.astype(np.int32, copy=False)
    max_seg = int(lbl.max())

    kmeans_lut = np.full(max_seg + 1, -1, dtype=np.int32)
    for seg_id, km_id in slic_to_kmeans.items():
        if seg_id <= max_seg:
            kmeans_lut[int(seg_id)] = int(km_id)

    pairs = _adjacent_pairs_4conn(lbl)
    uf = _UnionFind(max_seg + 1)
    a, b = pairs[:, 0], pairs[:, 1]
    for u, v in pairs[kmeans_lut[a] == kmeans_lut[b]]:
        uf.union(int(u), int(v))

    roots = np.fromiter((uf.find(i) for i in range(max_seg + 1)), dtype=np.int32, count=max_seg + 1)
    _, new_ids = np.unique(roots, return_inverse=True)
    seg_to_merged = new_ids.astype(np.int32)

    merged = seg_to_merged[lbl]

    new_mapping = {
        int(mid): int(kmeans_lut[int(np.flatnonzero(seg_to_merged == mid)[0])])
        for mid in np.unique(merged)
    }
    slic_to_kmeans.clear()
    slic_to_kmeans.update(new_mapping)

    return merged


# ---------------------------------------------------------------------------
# Main pipeline entry point
# ---------------------------------------------------------------------------

def run_single_config(
    *,
    image: np.ndarray,
    outdir: str,
    scale: float,
    prezoom: float,
    sigma: float,
    color_count: int,
    threshold: float,
    args,
    minsizefactor: float,
) -> None:
    """
    Execute one full Paint-by-Numbers pipeline run for the given parameters.

    Parameters mirror the argparse args in main.py.  The function is designed
    to be called in a grid-search loop.
    """
    global _RUN_INDEX

    # Build unique string identifiers used for file naming and folder keys
    param_str = (
        f"zm{format_param(prezoom)}_"
        f"sc{format_param(scale)}_"
        f"msf{format_param(minsizefactor)}_"
        f"sig{format_param(sigma)}_"
        f"thr{format_param(threshold)}_"
        f"clr{int(color_count)}"
    )
    run_name = (
        f"zm-{format_param(prezoom)}_"
        f"sc-{format_param(scale)}_"
        f"msf-{format_param(minsizefactor)}_"
        f"sig-{format_param(sigma)}_"
        f"thr-{format_param(threshold)}_"
        f"clr-{int(color_count)}_"
        f"lsf-{format_param(args.label_scale_factor)}"
    )

    debug_folder = os.path.join(outdir, "runs", run_name)
    os.makedirs(debug_folder, exist_ok=True)

    _RUN_INDEX += 1
    set_log_prefix("")
    print(f"run{_RUN_INDEX}")
    set_log_prefix("\t")
    _log(f"params: {param_str}  jointhresh={format_param(threshold)}")
    _log(f"out:    {debug_folder}")

    # Cached output paths
    kmeans_image_path = os.path.join(debug_folder, f"kmeans_image_{param_str}.png")
    kmeans_centers_path = os.path.join(debug_folder, f"kmeans_centers_{param_str}.npy")
    kmeans_labels_path = os.path.join(debug_folder, f"kmeans_labels_{param_str}.npy")
    slic_labeled_image_path = os.path.join(debug_folder, f"slic_labeled_image_{param_str}.npy")

    cache_files = [kmeans_image_path, kmeans_centers_path, kmeans_labels_path, slic_labeled_image_path]

    if all(os.path.isfile(p) for p in cache_files):
        # ----------------------------------------------------------------
        # Cache hit — load saved results and skip heavy computation
        # ----------------------------------------------------------------
        _log("Cache hit — loading saved results")
        kmeans_image = imageio.imread(kmeans_image_path)
        reduced_colors = np.load(kmeans_centers_path)
        kmeans_labels = np.load(kmeans_labels_path).astype(np.int64)
        slic_labeled_image = np.load(slic_labeled_image_path)

        _copy_to_compare_views(
            base_outdir=outdir, prezoom=prezoom, scale=scale, sigma=sigma,
            threshold=threshold, color_count=color_count, minsizefactor=minsizefactor,
            filename=f"kmeans_image_{param_str}.png", src_path=kmeans_image_path,
        )
        if not args.save:
            return
    else:
        # ----------------------------------------------------------------
        # Full run — segment → average colour → kmeans → post-process
        # ----------------------------------------------------------------

        # 1. Felzenszwalb segmentation
        _log("Segmenting…")
        t0 = time.time()
        slic_labeled_image = make_shapes(
            segment_count=scale,
            image=image,
            sigma=sigma * prezoom,  # scale sigma with zoom level
            minsizefactor=minsizefactor,
            prezoom=prezoom,
        )
        _log(f"Segmentation done ({time.time() - t0:.2f}s)")

        # 2. Per-segment average colour image
        _log("Building averaged colour image…")
        t0 = time.time()
        simpler_image = fast_label_avg_image(slic_labeled_image, image)
        _log(f"Done ({time.time() - t0:.2f}s)")

        if args.save:
            imageio.imwrite(
                os.path.join(debug_folder, f"simplified_image_raw_{param_str}.png"),
                simpler_image,
            )

        # 3. KMeans colour reduction
        _log("KMeans colour reduction…")
        t0 = time.time()
        kmeans_image, reduced_colors, kmeans_labels = reduce_colors_kmeans(simpler_image, int(color_count))
        imageio.imwrite(kmeans_image_path, kmeans_image)
        _log(f"Done ({time.time() - t0:.2f}s)")

        # 4. Segmentation post-processing
        #    Pipeline: raw → enforce thickness → enforce 4-connectivity → fill holes
        #    (v4 consistently gives the best results for PBN output)
        _log("Post-processing segmentation…")
        t0 = time.time()

        v0 = slic_labeled_image                                              # raw
        v1 = fill_segmentation_holes(enforce_4_connectivity(v0.copy()))     # 4-conn → fill
        v2 = fill_segmentation_holes(enforce_minimum_thickness_fastest(     # thickness → fill
            v0.copy(), args.min_thickness))
        v3 = fill_segmentation_holes(enforce_minimum_thickness_fastest(     # 4-conn → thickness → fill
            v1.copy(), args.min_thickness))
        v4 = fill_segmentation_holes(enforce_4_connectivity(v2.copy()))     # thickness → 4-conn → fill  ← USED

        slic_labeled_image = v4

        # Save KMeans previews for each variant (useful during parameter tuning)
        for name, seg in [("v0_raw", v0), ("v1_4conn", v1), ("v2_thick", v2),
                          ("v3_4conn_then_thick", v3), ("v4_thick_then_4conn", v4)]:
            tmp_img, _, _ = reduce_colors_kmeans(fast_label_avg_image(seg, image), int(color_count))
            imageio.imwrite(os.path.join(debug_folder, f"kmeans_{name}_{param_str}.png"), tmp_img)

        _log(f"Post-processing done ({time.time() - t0:.2f}s)")

        # Copy best result to per-parameter compare folders
        _copy_to_compare_views(
            base_outdir=outdir, prezoom=prezoom, scale=scale, sigma=sigma,
            threshold=threshold, color_count=color_count, minsizefactor=minsizefactor,
            filename=f"kmeans_image_{param_str}.png", src_path=kmeans_image_path,
        )

        if args.save:
            np.save(slic_labeled_image_path, slic_labeled_image)
            np.save(kmeans_centers_path, reduced_colors)
            np.save(kmeans_labels_path, kmeans_labels)
        else:
            return

    # ----------------------------------------------------------------
    # Palette + labeling (only reached when args.save is True)
    # ----------------------------------------------------------------

    # Colour usage statistics
    unique_labels, counts = np.unique(kmeans_labels, return_counts=True)
    color_percentages = [
        {
            "color_label": int(lbl),
            "color_rgb": reduced_colors[lbl].astype(int).tolist(),
            "count": int(cnt),
            "percentage": float(cnt / kmeans_labels.size * 100),
        }
        for lbl, cnt in zip(unique_labels, counts)
    ]

    _log("Generating colour palette…")
    t0 = time.time()
    create_color_palette(reduced_colors, color_percentages, debug_folder, param_str)
    _log(f"Done ({time.time() - t0:.2f}s)")

    # Map segments → KMeans IDs then merge adjacent same-colour regions
    _log("Mapping segments → KMeans and merging…")
    t0 = time.time()
    slic_to_kmeans_dict, _ = map_kmeans_to_slic(slic_labeled_image, kmeans_labels)
    slic_labeled_image = merge_segments_by_kmeans_adjacency(slic_labeled_image, slic_to_kmeans_dict)
    _log(f"Done ({time.time() - t0:.2f}s)")

    # Labeled output (coloured + white/line-art versions)
    _log("Creating labeled output images…")
    t0 = time.time()
    create_labeled_image(
        kmeans_image,
        slic_labeled_image,
        kmeans_labels,
        np.array([int(c) for c in args.border.split(",")], dtype=np.uint8),
        debug_folder,
        param_str,
        scale_factor=args.label_scale_factor,
    )
    _log(f"Done ({time.time() - t0:.2f}s)")
