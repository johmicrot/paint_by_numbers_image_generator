"""End-to-end pipeline for a single parameter configuration.

  1. Edge-preserving (mean-shift) smoothing
  2. Palette fit (KMeans in CIELAB) and per-pixel quantisation
  3. Graph-cut relabelling (Potts model): colour error vs. boundary length
  4. Region cleanup: boundary smoothing, minimum width, small-region absorption
  5. With --save: colour sheet, labeled rasters and SVGs
"""

import json
import logging
import os
import time

import numpy as np
from PIL import Image

from paint_by_numbers.color_reduction import fit_palette, pairwise_delta_e, quantize, rgb_uint8_to_lab
from paint_by_numbers.diagnostics import render_palette_joins
from paint_by_numbers.fidelity import delta_e_map, fidelity_stats, render_heatmap
from paint_by_numbers.graphcut import potts_labels
from paint_by_numbers.labeling import analyze_regions, render_labeled_rasters
from paint_by_numbers.palette import create_color_palette
from paint_by_numbers.regions import (
    absorb_small_regions,
    enforce_min_width,
    label_regions,
    smooth_boundaries,
)
from paint_by_numbers.smoothing import auto_spatial_radius, mean_shift_smooth
from paint_by_numbers.svg_export import write_svg
from paint_by_numbers.utils import format_param

logger = logging.getLogger(__name__)


def _save_png(path: str, array: np.ndarray) -> None:
    Image.fromarray(array).save(path)


def run_single_config(
    *,
    image: np.ndarray,
    outdir: str,
    color_count: int,
    smooth: float,
    min_area: int,
    boundary_sigma: float,
    min_width: int = 3,
    spatial_radius: int = None,
    work_width: int = 1400,
    skin_boost: bool = False,
    min_palette_delta_e: float = 4.0,
    gc_lambda: float = 8.0,
    gc_cycles: int = 1,
    save: bool = False,
    debug: bool = False,
    no_cache: bool = False,
    label_scale_factor: float = 2.0,
    border_color=None,
    print_width_cm: float = None,
    seed: int = 0,
    run_index: int = 0,
    stage_cache: dict = None,
) -> dict:
    """Execute one full pipeline run and return a stats dict.

    *stage_cache* (optional dict shared across grid-search runs) memoises the
    smoothed image, the palette, the raw quantisation and the graph-cut labels,
    which depend only on a subset of the parameters, so a grid over min_area /
    boundary_sigma / min_width costs only the cleanup step per configuration.
    """
    if border_color is None:
        border_color = np.array([50, 50, 50], dtype=np.uint8)
    if spatial_radius is None:
        spatial_radius = auto_spatial_radius(image, work_width)

    param_str = (
        f"clr{int(color_count)}_"
        f"sm{format_param(float(smooth))}_"
        f"ma{int(min_area)}_"
        f"bs{format_param(float(boundary_sigma))}_"
        f"mw{int(min_width)}_"
        f"pd{format_param(float(min_palette_delta_e))}_"
        f"gc{format_param(float(gc_lambda))}"
    )
    run_dir = os.path.join(outdir, "runs", param_str)
    os.makedirs(run_dir, exist_ok=True)

    logger.info("=== Run %d: %s ===", run_index, param_str)
    logger.info("out: %s", run_dir)

    quantized_path = os.path.join(run_dir, f"quantized_{param_str}.png")
    index_path = os.path.join(run_dir, f"index_{param_str}.png")
    palette_path = os.path.join(run_dir, f"palette_{param_str}.npy")
    stats_path = os.path.join(run_dir, f"stats_{param_str}.json")
    heatmap_path = os.path.join(run_dir, f"fidelity_{param_str}.png")
    cache_files = [quantized_path, index_path, palette_path]

    t_run = time.time()
    if not no_cache and all(os.path.isfile(p) for p in cache_files):
        logger.info("Cache hit -- loading index map and palette")
        idx = np.array(Image.open(index_path)).astype(np.int32)
        centers_rgb = np.load(palette_path)
        centers_lab = rgb_uint8_to_lab(centers_rgb)
        palette_info = {}
        quantized = centers_rgb[idx]
    else:
        cache = stage_cache if stage_cache is not None else {}
        key_smooth = ("smoothed", float(smooth), int(spatial_radius), int(work_width))
        key_palette = ("palette", key_smooth, int(color_count), bool(skin_boost), float(min_palette_delta_e), int(seed))
        key_quant = ("quantized", key_palette)
        key_gc = ("graphcut", key_quant, float(gc_lambda), int(gc_cycles), int(work_width))

        t0 = time.time()
        smoothed = cache.get(key_smooth)
        if smoothed is None:
            smoothed = mean_shift_smooth(image, spatial_radius, smooth, work_width)
            cache[key_smooth] = smoothed
            logger.info("Smoothing done (%.2fs)  sp=%d sr=%s", time.time() - t0, spatial_radius, smooth)
        else:
            logger.info("Smoothing reused from cache  sp=%d sr=%s", spatial_radius, smooth)
        if debug:
            _save_png(os.path.join(run_dir, f"smoothed_{param_str}.png"), smoothed)

        t0 = time.time()
        palette = cache.get(key_palette)
        if palette is None:
            palette = fit_palette(smoothed, int(color_count), skin_boost=skin_boost,
                                  min_delta_e=min_palette_delta_e, seed=seed)
            cache[key_palette] = palette
        centers_lab, centers_rgb, palette_info = palette
        idx = cache.get(key_quant)
        if idx is None:
            idx = quantize(smoothed, centers_lab)
            cache[key_quant] = idx.astype(np.uint8)
            logger.info("Palette + quantisation done (%.2fs)", time.time() - t0)
        else:
            idx = idx.astype(np.int32)
            logger.info("Palette + quantisation reused from cache")
        if debug:
            _save_png(os.path.join(run_dir, f"quantized_raw_{param_str}.png"), centers_rgb[idx])

        def _graph_cut(index_map, palette_lab):
            return potts_labels(smoothed, palette_lab, index_map, lam=gc_lambda,
                                max_cycles=gc_cycles, work_width=work_width)

        if gc_lambda > 0:
            t0 = time.time()
            idx_gc = cache.get(key_gc)
            if idx_gc is None:
                idx = _graph_cut(idx, centers_lab)
                cache[key_gc] = idx.astype(np.uint8)
                logger.info("Graph cut done (%.2fs)  lambda=%s", time.time() - t0, gc_lambda)
            else:
                idx = idx_gc.astype(np.int32)
                logger.info("Graph cut reused from cache  lambda=%s", gc_lambda)
            if debug:
                _save_png(os.path.join(run_dir, f"graphcut_{param_str}.png"), centers_rgb[idx])

        t0 = time.time()
        def _cleanup(index_map, palette_lab):
            index_map = smooth_boundaries(index_map, len(palette_lab), boundary_sigma)
            index_map = enforce_min_width(index_map, int(min_width))
            return absorb_small_regions(index_map, pairwise_delta_e(palette_lab), int(min_area))

        idx = _cleanup(idx, centers_lab)
        logger.info("Region cleanup done (%.2fs)", time.time() - t0)

        raw_centers = palette_info.get("raw_centers_lab")
        if debug and raw_centers is not None:
            t0 = time.time()
            key_raw = ("quantized_raw", key_palette)
            idx_raw = cache.get(key_raw)
            if idx_raw is None:
                idx_raw = quantize(smoothed, raw_centers)
                cache[key_raw] = idx_raw.astype(np.uint8)
            idx_raw = idx_raw.astype(np.int32)
            if gc_lambda > 0:
                idx_raw = _graph_cut(idx_raw, raw_centers)
            idx_raw = _cleanup(idx_raw, raw_centers)
            joins_stats = render_palette_joins(centers_rgb[idx], idx_raw, idx,
                                               os.path.join(run_dir, f"palette_joins_{param_str}.png"))
            palette_info = {**palette_info, **joins_stats}
            logger.info("Palette joins image done (%.2fs)", time.time() - t0)

        quantized = centers_rgb[idx]
        _save_png(quantized_path, quantized)
        _save_png(index_path, idx.astype(np.uint8))
        np.save(palette_path, centers_rgb)

    n_colors = len(centers_rgb)
    comp, comp_color, areas = label_regions(idx)
    n_regions = len(areas)
    stats = {
        "params": param_str,
        "regions": int(n_regions),
        "colors": int(n_colors),
        "colors_used": int(len(np.unique(comp_color))),
        **{k: int(v) for k, v in palette_info.items() if isinstance(v, (int, np.integer))},
        "area_min": int(areas.min()),
        "area_median": float(np.median(areas)),
        "area_p10": float(np.percentile(areas, 10)),
    }
    t0 = time.time()
    de = delta_e_map(image, centers_lab, idx)
    stats.update(fidelity_stats(de))
    render_heatmap(de, heatmap_path)
    del de
    logger.info("Fidelity done (%.2fs)", time.time() - t0)
    logger.info("Regions: %d | smallest %d px | median %.0f px | colours used %d/%d | delta E mean %.1f p95 %.1f",
                n_regions, stats["area_min"], stats["area_median"], stats["colors_used"], n_colors,
                stats["delta_e_mean"], stats["delta_e_p95"])

    stats["seconds"] = round(time.time() - t_run, 2)
    if not save:
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        return stats

    # ---- Full outputs: colour sheet, labeled rasters, SVGs --------------------
    t0 = time.time()
    percentages = np.bincount(idx.ravel(), minlength=n_colors) / idx.size * 100.0
    create_color_palette(centers_rgb, percentages, run_dir, param_str)

    geoms = analyze_regions(comp, n_regions)
    numbers = comp_color + 1
    logger.info("Region geometry done (%.2fs)", time.time() - t0)

    t0 = time.time()
    skipped = render_labeled_rasters(
        quantized, geoms, numbers, border_color, run_dir, param_str, scale=label_scale_factor,
    )
    h, w = idx.shape
    write_svg(os.path.join(run_dir, f"pbn_outline_{param_str}.svg"), w, h, geoms, numbers,
              border_rgb=border_color, print_width_cm=print_width_cm)
    write_svg(os.path.join(run_dir, f"pbn_color_{param_str}.svg"), w, h, geoms, numbers,
              fills_rgb=centers_rgb[comp_color], border_rgb=border_color, print_width_cm=print_width_cm)
    logger.info("Labeled rasters + SVGs done (%.2fs)", time.time() - t0)

    if skipped:
        logger.warning("%d region(s) too narrow to receive a number (inscribed radius < 2 px); "
                       "raise --min_width or --min_area to remove them", skipped)
    stats["unlabeled_regions"] = int(skipped)
    stats["seconds"] = round(time.time() - t_run, 2)
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    return stats
