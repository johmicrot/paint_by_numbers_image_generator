"""End-to-end pipeline for a single parameter configuration.

  0. Optional saturation, contrast and brightness boost of the photo
  1. Edge-preserving (mean-shift) smoothing
  2. Palette fit (KMeans in CIELAB) and per-pixel quantisation; with a paint
     set, every palette colour becomes a mix of its tubes, with a recipe
  3. Graph-cut relabelling (Potts model): colour error vs. boundary length
  4. Region cleanup: boundary smoothing, minimum width, small-region absorption
  5. With --save: colour sheet, labeled rasters and SVGs
"""

import json
import logging
import os
import time

import cv2
import numpy as np
from PIL import Image

from paint_by_numbers.adjust import adjust_colors
from paint_by_numbers.color_reduction import fit_palette, pairwise_delta_e, quantize, rgb_uint8_to_lab
from paint_by_numbers.diagnostics import render_palette_joins
from paint_by_numbers.fidelity import delta_e_map, fidelity_stats, render_heatmap
from paint_by_numbers.focus import focus_tag
from paint_by_numbers.graphcut import potts_labels
from paint_by_numbers.labeling import analyze_regions, paint_labels, place_numbers, render_labeled_rasters
from paint_by_numbers.mixing import get_paint_set, load_recipes, mix_palette, save_recipes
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
    min_size_mm: float,
    boundary_sigma: float,
    px_per_mm: float,
    print_width_cm: float,
    min_width_mm: float = 2.0,
    spatial_radius: int = None,
    work_width: int = 1400,
    skin_boost: bool = False,
    saturation: float = 1.0,
    contrast: float = 1.0,
    brightness: float = 1.0,
    focus: np.ndarray = None,
    focus_weight: float = 1.0,
    focus_min_size_mm: float = 2.0,
    focus_min_width_mm: float = 1.0,
    min_palette_delta_e: float = 4.0,
    gc_lambda: float = 8.0,
    gc_cycles: int = 1,
    save: bool = False,
    debug: bool = False,
    no_cache: bool = False,
    label_scale_factor: float = 2.0,
    small_number_mm: float = 1.3,
    label_style: str = "letters",
    paint_set: str = None,
    border_color=None,
    seed: int = 0,
    run_index: int = 0,
    stage_cache: dict = None,
) -> dict:
    """Execute one full pipeline run and return a stats dict.

    Paintability limits are given in millimetres on the printed sheet and
    converted with *px_per_mm* (image width / print width): a region must be
    at least *min_size_mm* square in area and *min_width_mm* across at its
    narrowest. *print_width_cm* only names the run, so runs at different
    print sizes never collide.

    *saturation*, *contrast* and *brightness* boost the photo before anything
    else (see adjust.adjust_colors); every later step and the fidelity score
    then work from the boosted photo. With all three at 1 the run is unchanged.

    *focus* (optional (H, W) bool mask) marks the subject. Its pixels count
    *focus_weight* times in the palette fit, and regions inside it may be as
    small as *focus_min_size_mm* / *focus_min_width_mm* (never larger than the
    limits for the rest of the image). Without a mask the run is unchanged.

    *paint_set* (optional id of a set in paint_sets/) limits the palette to
    colours its tubes can mix: every palette colour is replaced by the closest
    mix, and the colour sheet gets the recipe. Without it the run is unchanged.

    *stage_cache* (optional dict shared across grid-search runs) memoises the
    smoothed image, the palette, the raw quantisation and the graph-cut labels,
    which depend only on a subset of the parameters, so a grid over min_area /
    boundary_sigma / min_width costs only the cleanup step per configuration.
    """
    if border_color is None:
        border_color = np.array([50, 50, 50], dtype=np.uint8)
    if spatial_radius is None:
        spatial_radius = auto_spatial_radius(image, work_width)
    min_width_px = max(1, int(round(min_width_mm * px_per_mm)))
    min_area_px = max(1, int(round((min_size_mm * px_per_mm) ** 2)))

    param_str = (
        f"clr{int(color_count)}_"
        f"sm{format_param(float(smooth))}_"
        f"ms{format_param(float(min_size_mm))}_"
        f"bs{format_param(float(boundary_sigma))}_"
        f"mw{format_param(float(min_width_mm))}_"
        f"pd{format_param(float(min_palette_delta_e))}_"
        f"gc{format_param(float(gc_lambda))}_"
        f"pw{format_param(float(print_width_cm))}"
    )
    boosted = saturation != 1 or contrast != 1 or brightness != 1
    if boosted:
        param_str += f"_sat{format_param(float(saturation))}_con{format_param(float(contrast))}"
        if brightness != 1:
            param_str += f"_bri{format_param(float(brightness))}"
    if focus is not None and not focus.any():
        focus = None
    focus_id = None      # set when the palette fit is weighted
    fine_focus = None    # the mask, when regions inside it get smaller limits
    focus_min_area_px = focus_min_width_px = None
    if focus is not None:
        focus_min_size_mm = min(float(focus_min_size_mm), float(min_size_mm))
        focus_min_width_mm = min(float(focus_min_width_mm), float(min_width_mm))
        weighted = focus_weight != 1
        finer = focus_min_size_mm < min_size_mm or focus_min_width_mm < min_width_mm
        if weighted or finer:
            tag = focus_tag(focus)
            param_str += (f"_fw{format_param(float(focus_weight))}"
                          f"_fms{format_param(focus_min_size_mm)}"
                          f"_fmw{format_param(focus_min_width_mm)}_fb{tag}")
        if weighted:
            focus_id = tag
        focus_min_width_px = max(1, int(round(focus_min_width_mm * px_per_mm)))
        focus_min_area_px = max(1, int(round((focus_min_size_mm * px_per_mm) ** 2)))
        if finer:
            fine_focus = focus
    if paint_set:
        param_str += f"_ps{paint_set.replace('-', '')}"
    run_dir = os.path.join(outdir, "runs", param_str)
    os.makedirs(run_dir, exist_ok=True)

    logger.info("=== Run %d: %s ===", run_index, param_str)
    logger.info("out: %s", run_dir)
    logger.info("Scale %.2f px/mm: min size %s mm = %d px area, min width %s mm = %d px",
                px_per_mm, format_param(float(min_size_mm)), min_area_px,
                format_param(float(min_width_mm)), min_width_px)
    if fine_focus is not None:
        logger.info("Inside the focus region: min size %s mm = %d px area, min width %s mm = %d px",
                    format_param(focus_min_size_mm), focus_min_area_px,
                    format_param(focus_min_width_mm), focus_min_width_px)

    quantized_path = os.path.join(run_dir, f"quantized_{param_str}.png")
    index_path = os.path.join(run_dir, f"index_{param_str}.png")
    palette_path = os.path.join(run_dir, f"palette_{param_str}.npy")
    stats_path = os.path.join(run_dir, f"stats_{param_str}.json")
    heatmap_path = os.path.join(run_dir, f"fidelity_{param_str}.png")
    recipes_path = os.path.join(run_dir, f"recipes_{param_str}.json")
    cache_files = [quantized_path, index_path, palette_path] + ([recipes_path] if paint_set else [])
    recipes = mix_merged = None

    t_run = time.time()
    cache = stage_cache if stage_cache is not None else {}
    key_adjust = ("adjusted", float(saturation), float(contrast), float(brightness))
    if boosted:
        adjusted = cache.get(key_adjust)
        if adjusted is None:
            adjusted = adjust_colors(image, float(saturation), float(contrast), float(brightness))
            cache[key_adjust] = adjusted
            logger.info("Colour boost done (%.2fs)  saturation x%g contrast x%g brightness x%g",
                        time.time() - t_run, saturation, contrast, brightness)
        image = adjusted
        adjusted_path = os.path.join(run_dir, f"adjusted_{param_str}.png")
        if (save or debug) and (no_cache or not os.path.isfile(adjusted_path)):
            _save_png(adjusted_path, image)

    if not no_cache and all(os.path.isfile(p) for p in cache_files):
        logger.info("Cache hit -- loading index map and palette")
        idx = np.array(Image.open(index_path)).astype(np.int32)
        centers_rgb = np.load(palette_path)
        centers_lab = rgb_uint8_to_lab(centers_rgb)
        palette_info = {}
        if paint_set:
            recipes, mix_merged = load_recipes(recipes_path)
        quantized = centers_rgb[idx]
    else:
        key_smooth = ("smoothed", key_adjust, float(smooth), int(spatial_radius), int(work_width))
        key_palette = ("palette", key_smooth, int(color_count), bool(skin_boost), float(min_palette_delta_e), int(seed),
                       focus_id, float(focus_weight) if focus_id else None)
        key_colors = ("mixed", key_palette, paint_set) if paint_set else key_palette
        key_quant = ("quantized", key_colors)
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
            weights = None if focus_id is None else np.where(focus, float(focus_weight), 1.0)
            palette = fit_palette(smoothed, int(color_count), skin_boost=skin_boost, pixel_weights=weights,
                                  min_delta_e=min_palette_delta_e, seed=seed)
            cache[key_palette] = palette
        centers_lab, centers_rgb, palette_info = palette
        if paint_set:
            mixed = cache.get(key_colors)
            if mixed is None:
                t_mix = time.time()
                mixed = mix_palette(get_paint_set(paint_set), centers_lab, min_palette_delta_e)
                cache[key_colors] = mixed
                logger.info("Mixing recipes done (%.2fs): %d paints from %d palette colours",
                            time.time() - t_mix, len(mixed[0]), len(centers_lab))
            centers_rgb, recipes, mix_merged = mixed
            centers_lab = rgb_uint8_to_lab(centers_rgb)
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
            index_map = enforce_min_width(index_map, min_width_px, fine_focus, focus_min_width_px)
            return absorb_small_regions(index_map, pairwise_delta_e(palette_lab), min_area_px,
                                        focus=fine_focus, focus_min_area=focus_min_area_px)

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
        if paint_set:
            save_recipes(recipes_path, get_paint_set(paint_set), recipes, mix_merged)

    n_colors = len(centers_rgb)
    comp, comp_color, areas = label_regions(idx)
    n_regions = len(areas)
    stats = {
        "params": param_str,
        "print_width_cm": float(print_width_cm),
        "px_per_mm": round(float(px_per_mm), 3),
        "saturation": float(saturation),
        "contrast": float(contrast),
        "brightness": float(brightness),
        "min_area_px": int(min_area_px),
        "min_width_px": int(min_width_px),
        "regions": int(n_regions),
        "colors": int(n_colors),
        "colors_used": int(len(np.unique(comp_color))),
        **{k: int(v) for k, v in palette_info.items() if isinstance(v, (int, np.integer))},
        "area_min": int(areas.min()),
        "area_median": float(np.median(areas)),
        "area_p10": float(np.percentile(areas, 10)),
        # Side of the square with the same area, on the printed sheet.
        "region_min_mm": round(float(np.sqrt(areas.min())) / px_per_mm, 2),
        "region_median_mm": round(float(np.sqrt(np.median(areas))) / px_per_mm, 2),
    }
    if paint_set:
        mix_error = [r["delta_e"] for r in recipes]
        stats["paint_set"] = paint_set
        stats["mix_delta_e_mean"] = round(float(np.mean(mix_error)), 2)
        stats["mix_delta_e_max"] = round(float(np.max(mix_error)), 2)
        stats["mix_merged"] = int(mix_merged)
        logger.info("Paint set %s: mixes are delta E %.1f from the wanted colours on average, %.1f at most; "
                    "%d paint(s) merged", paint_set, stats["mix_delta_e_mean"], stats["mix_delta_e_max"], mix_merged)
    t0 = time.time()
    de = delta_e_map(image, centers_lab, idx)
    stats.update(fidelity_stats(de))
    if focus is not None:
        in_focus = cv2.resize(focus.astype(np.uint8), de.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        stats["focus_weight"] = float(focus_weight)
        stats["focus_min_area_px"] = int(focus_min_area_px)
        stats["focus_min_width_px"] = int(focus_min_width_px)
        inside = np.bincount(comp.ravel(), weights=focus.ravel(), minlength=n_regions)
        stats["focus_regions"] = int((inside * 2 >= areas).sum())
        stats["focus_colors"] = int(len(np.unique(idx[focus])))
        stats["focus_delta_e_mean"] = round(float(de[in_focus].mean()), 2) if in_focus.any() else None
    render_heatmap(de, heatmap_path)
    del de
    logger.info("Fidelity done (%.2fs)", time.time() - t0)
    logger.info("Regions: %d | smallest %.1f mm | median %.1f mm | colours used %d/%d | delta E mean %.1f p95 %.1f",
                n_regions, stats["region_min_mm"], stats["region_median_mm"], stats["colors_used"], n_colors,
                stats["delta_e_mean"], stats["delta_e_p95"])
    if focus is not None:
        logger.info("Focus region: %d regions | %d colours used inside | delta E mean %s",
                    stats["focus_regions"], stats["focus_colors"], stats["focus_delta_e_mean"])

    stats["seconds"] = round(time.time() - t_run, 2)
    if not save:
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        return stats

    # ---- Full outputs: colour sheet, labeled rasters, SVGs --------------------
    t0 = time.time()
    percentages = np.bincount(idx.ravel(), minlength=n_colors) / idx.size * 100.0
    paints = paint_labels(n_colors, label_style)
    tubes = get_paint_set(paint_set) if paint_set else None
    create_color_palette(centers_rgb, percentages, run_dir, param_str, paints, recipes=recipes, paint_set=tubes)

    geoms = analyze_regions(comp, n_regions)
    labels = [paints[c] for c in comp_color]
    placed = place_numbers(comp, geoms, labels, px_per_mm, small_number_mm)
    logger.info("Region geometry done (%.2fs)", time.time() - t0)

    t0 = time.time()
    render_labeled_rasters(quantized, geoms, labels, border_color, run_dir, param_str, scale=label_scale_factor)
    h, w = idx.shape
    write_svg(os.path.join(run_dir, f"pbn_outline_{param_str}.svg"), w, h, geoms, labels,
              px_per_mm=px_per_mm, border_rgb=border_color)
    write_svg(os.path.join(run_dir, f"pbn_color_{param_str}.svg"), w, h, geoms, labels,
              px_per_mm=px_per_mm, fills_rgb=centers_rgb[comp_color], border_rgb=border_color)
    logger.info("Labeled rasters + SVGs done (%.2fs)", time.time() - t0)

    limits = "--focus_min_width_mm or --focus_min_size_mm" if fine_focus is not None else "--min_width_mm or --min_size_mm"
    if placed["small"]:
        logger.info("%d number(s) are smaller than 2 mm to fit their region; %d of them still do not fit and "
                    "touch the outline. Raise %s for fewer of them", placed["small"], placed["spilling"], limits)
    if placed["unlabeled"]:
        logger.warning("%d region(s) too narrow to receive a number (inscribed radius under 1 mm); "
                       "raise %s to remove them", placed["unlabeled"], limits)
    stats["small_numbers"] = int(placed["small"])
    stats["numbers_not_fitting"] = int(placed["spilling"])
    stats["unlabeled_regions"] = int(placed["unlabeled"])
    stats["seconds"] = round(time.time() - t_run, 2)
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    return stats
