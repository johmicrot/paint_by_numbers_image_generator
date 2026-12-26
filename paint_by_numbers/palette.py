"""Generates the colour-sheet PNG and CSV: one row per paint."""

import csv
import logging
import os

from PIL import Image, ImageDraw

from paint_by_numbers.utils import load_font

logger = logging.getLogger(__name__)


def create_color_palette(centers_rgb, percentages, output_dir, param_str, labels=None):
    """Write palette_{param}.png and palette_{param}.csv.

    Parameters
    ----------
    centers_rgb : (K, 3) uint8 -- palette colours; row i is paint number i+1
    labels      : (K,) str -- what the sheet calls each paint; default its number
    percentages : (K,) floats -- share of the image covered by each colour
    output_dir  : str
    param_str   : str
    """
    palette_width = 900
    block = 50
    spacing = 20
    bar_x0 = spacing + block + spacing + 300
    bar_max_width = 400
    bar_height = 30

    num_colors = len(centers_rgb)
    if labels is None:
        labels = [str(i + 1) for i in range(num_colors)]
    palette_height = num_colors * (block + spacing) + spacing
    img = Image.new("RGB", (palette_width, palette_height), "white")
    draw = ImageDraw.Draw(img)
    font = load_font(16)
    small = load_font(13)

    png_path = os.path.join(output_dir, f"palette_{param_str}.png")
    csv_path = os.path.join(output_dir, f"palette_{param_str}.csv")

    with open(csv_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=["Number", "Label", "R", "G", "B", "Hex", "Percentage"])
        writer.writeheader()

        for i, (center, pct) in enumerate(zip(centers_rgb, percentages)):
            rgb = tuple(int(c) for c in center)
            hex_value = "#{:02X}{:02X}{:02X}".format(*rgb)
            y0 = spacing + i * (block + spacing)

            draw.rectangle([(spacing, y0), (spacing + block, y0 + block)], fill=rgb, outline="black")
            tx = spacing + block + spacing
            draw.text((tx, y0), f"#{labels[i]}", fill="black", font=font)
            draw.text((tx, y0 + 22), f"RGB {rgb}   {hex_value}", fill="black", font=small)

            bar_y0 = y0 + (block - bar_height) // 2
            bar_x1 = bar_x0 + (pct / 100.0) * bar_max_width
            draw.rectangle([(bar_x0, bar_y0), (bar_x1, bar_y0 + bar_height)], fill=rgb)
            draw.rectangle([(bar_x0, bar_y0), (bar_x0 + bar_max_width, bar_y0 + bar_height)],
                           outline="black", width=2)
            draw.text((bar_x0 + bar_max_width + 10, bar_y0 + 6), f"{pct:.2f}%", fill="black", font=small)

            writer.writerow({"Number": i + 1, "Label": labels[i], "R": rgb[0], "G": rgb[1], "B": rgb[2],
                             "Hex": hex_value, "Percentage": f"{pct:.2f}"})

    img.save(png_path)
    logger.info("Palette saved: %s", png_path)
