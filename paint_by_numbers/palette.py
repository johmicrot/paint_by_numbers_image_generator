"""Generates the colour-sheet PNG and CSV: one row per paint."""

import csv
import logging
import os

from PIL import Image, ImageDraw

from paint_by_numbers.mixing import format_parts
from paint_by_numbers.utils import load_font

logger = logging.getLogger(__name__)


def create_color_palette(centers_rgb, percentages, output_dir, param_str, labels=None, recipes=None,
                         paint_set=None):
    """Write palette_{param}.png and palette_{param}.csv.

    Parameters
    ----------
    centers_rgb : (K, 3) uint8 -- palette colours; row i is paint number i+1
    labels      : (K,) str -- what the sheet calls each paint; default its number
    percentages : (K,) floats -- share of the image covered by each colour
    output_dir  : str
    param_str   : str
    recipes     : (K,) dicts with "parts" -- how to mix each paint from *paint_set*; default none
    paint_set   : mixing.PaintSet -- the tubes the recipes use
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
    font = load_font(16)
    small = load_font(13)

    header = []          # lines above the paints: what the recipes mean
    top = 0
    if recipes is not None:
        recipe_texts = [format_parts(r["parts"]) for r in recipes]
        measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        recipe_x = spacing + block + spacing + int(max(measure.textlength(f"#{label}", font=font) for label in labels)) + 14
        bar_x0 = max(bar_x0, recipe_x + int(max(measure.textlength(t, font=font) for t in recipe_texts)) + 24)
        palette_width = bar_x0 + bar_max_width + 100
        tubes = [f"{code} = {name}" for code, name in zip(paint_set.codes, paint_set.names)]
        half = (len(tubes) + 1) // 2
        header = [
            f"Mixing recipes for {paint_set.name}. Amounts are parts by volume, with 100 for the tube there is most of.",
            "    ".join(tubes[:half]),
            "    ".join(tubes[half:]),
            "The colours come from a model of how these paints mix. Mix a little, compare with the swatch and adjust.",
        ]
        top = spacing + 20 * len(header)

    palette_height = top + num_colors * (block + spacing) + spacing
    img = Image.new("RGB", (palette_width, palette_height), "white")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(header):
        draw.text((spacing, spacing + 20 * i), line, fill="black", font=small)

    png_path = os.path.join(output_dir, f"palette_{param_str}.png")
    csv_path = os.path.join(output_dir, f"palette_{param_str}.csv")

    with open(csv_path, "w", newline="") as csvfile:
        fields = ["Number", "Label", "R", "G", "B", "Hex", "Percentage"] + (["Recipe"] if recipes is not None else [])
        writer = csv.DictWriter(csvfile, fieldnames=fields)
        writer.writeheader()

        for i, (center, pct) in enumerate(zip(centers_rgb, percentages)):
            rgb = tuple(int(c) for c in center)
            hex_value = "#{:02X}{:02X}{:02X}".format(*rgb)
            y0 = top + spacing + i * (block + spacing)

            draw.rectangle([(spacing, y0), (spacing + block, y0 + block)], fill=rgb, outline="black")
            tx = spacing + block + spacing
            draw.text((tx, y0), f"#{labels[i]}", fill="black", font=font)
            draw.text((tx, y0 + 22), f"RGB {rgb}   {hex_value}", fill="black", font=small)
            if recipes is not None:
                draw.text((recipe_x, y0), recipe_texts[i], fill="black", font=font)

            bar_y0 = y0 + (block - bar_height) // 2
            bar_x1 = bar_x0 + (pct / 100.0) * bar_max_width
            draw.rectangle([(bar_x0, bar_y0), (bar_x1, bar_y0 + bar_height)], fill=rgb)
            draw.rectangle([(bar_x0, bar_y0), (bar_x0 + bar_max_width, bar_y0 + bar_height)],
                           outline="black", width=2)
            draw.text((bar_x0 + bar_max_width + 10, bar_y0 + 6), f"{pct:.2f}%", fill="black", font=small)

            row = {"Number": i + 1, "Label": labels[i], "R": rgb[0], "G": rgb[1], "B": rgb[2],
                   "Hex": hex_value, "Percentage": f"{pct:.2f}"}
            if recipes is not None:
                row["Recipe"] = recipe_texts[i]
            writer.writerow(row)

    img.save(png_path)
    logger.info("Palette saved: %s", png_path)
