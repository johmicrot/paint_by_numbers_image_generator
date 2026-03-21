"""Draws numbered labels onto segmented output images."""

import logging
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.measure import regionprops
from skimage.segmentation import mark_boundaries

logger = logging.getLogger(__name__)


def _load_font(path, size):
    try:
        return ImageFont.truetype(path, size=size)
    except IOError:
        return ImageFont.load_default()


def _draw_labels_on_image(image, region_props, label_map, font_range):
    draw = ImageDraw.Draw(image)
    min_f, max_f = font_range
    fonts = {}

    for seg_id, lbl in label_map.items():
        prop = region_props.get(seg_id)
        if prop is None:
            continue

        y, x = prop.centroid
        font_size = int(np.clip(math.sqrt(prop.area) * 0.45, min_f, max_f))

        if font_size not in fonts:
            fonts[font_size] = _load_font("DejaVuSans-Bold.ttf", font_size)

        font = fonts[font_size]
        text = str(lbl)
        bbox = font.getbbox(text)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

        draw.text((x - tw // 2, y - th // 2), text, fill="black", font=font)

    return image


def create_labeled_image(
    kmeans_image,
    rag_label_image,
    kmeans_labels,
    border_color,
    output_dir,
    param_str,
    scale_factor=1,
    save_modifier="",
):
    """Create coloured and white labeled output images.

    Parameters
    ----------
    kmeans_image : (H, W, 3) uint8
    rag_label_image : (H, W) int
    kmeans_labels : flat int array
    border_color : (3,) uint8
    output_dir : str
    param_str : str
    scale_factor : float
    save_modifier : str
    """
    logger.info("Labeling %s", param_str)

    # Map RAG segment -> most common KMeans label
    flat_rag = rag_label_image.ravel()
    flat_km = kmeans_labels.ravel()

    num_rag = int(flat_rag.max()) + 1
    num_km = int(flat_km.max()) + 1

    combined = flat_rag.astype(np.int64) * num_km + flat_km
    counts = np.bincount(combined, minlength=num_rag * num_km).reshape(num_rag, num_km)
    modes = np.argmax(counts, axis=1)

    label_map = {int(i): int(modes[i]) for i in np.unique(flat_rag)}

    # Resize
    h, w = kmeans_image.shape[:2]
    new_size = (int(w * scale_factor), int(h * scale_factor))

    bg_color = Image.fromarray(kmeans_image).resize(new_size, Image.Resampling.LANCZOS)
    rag_up = cv2.resize(rag_label_image, new_size, interpolation=cv2.INTER_NEAREST)

    # Region centroids
    props = regionprops(rag_up + 1)
    region_props = {p.label - 1: p for p in props}

    # Boundaries
    blank = np.ones((new_size[1], new_size[0], 3), dtype=np.float32)
    boundaries = mark_boundaries(blank, rag_up, color=np.array(border_color) / 255.0)
    boundaries = Image.fromarray((boundaries * 255).astype(np.uint8))

    font_range = (1 * scale_factor, 5 * scale_factor)

    # Coloured version
    colored = _draw_labels_on_image(bg_color.copy(), region_props, label_map, font_range)
    colored = Image.blend(colored, boundaries, alpha=0.5)

    # White version
    white = Image.new("RGB", new_size, "white")
    white = _draw_labels_on_image(white, region_props, label_map, font_range)
    white = Image.blend(white, boundaries, alpha=0.5)

    os.makedirs(output_dir, exist_ok=True)
    colored.save(os.path.join(output_dir, f"labeled_image_{param_str}{save_modifier}.png"))
    white.save(os.path.join(output_dir, f"labeled_image_no_color_{param_str}{save_modifier}.png"))

    logger.info("Labeled images saved")
