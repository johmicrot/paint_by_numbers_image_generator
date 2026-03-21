"""Generates a colour-palette PNG and CSV with percentage bars."""

import csv
import logging
import os

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


def create_color_palette(centers, color_percentages, output_dir, param_str):
    """Create a colour palette image with percentage bars and save colour info to CSV.

    Parameters
    ----------
    centers : (N, 3) uint8 array -- RGB palette colours
    color_percentages : list of dict with keys 'percentage', etc.
    output_dir : str -- directory to write outputs into
    param_str : str -- parameter string for naming output files
    """
    palette_width = 900
    color_block_size = 50
    spacing = 20
    font_size = 14
    bar_max_width = 400
    bar_height = 30
    text_spacing = 5
    percentage_offset = 10

    num_colors = len(centers)
    palette_height = num_colors * (color_block_size + spacing) + spacing

    palette_image = Image.new("RGB", (palette_width, palette_height), "white")
    draw = ImageDraw.Draw(palette_image)

    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except IOError:
        font = ImageFont.load_default()

    palette_image_path = os.path.join(output_dir, f"color_palette_{param_str}.png")
    csv_file_path = os.path.join(output_dir, f"color_palette_{param_str}.csv")

    with open(csv_file_path, "w", newline="") as csvfile:
        fieldnames = ["Color Number", "RGB", "Hex", "HTML", "Percentage"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for i, (center, cp) in enumerate(zip(centers, color_percentages)):
            y0 = spacing + i * (color_block_size + spacing)
            y1 = y0 + color_block_size

            shape = [(spacing, y0), (spacing + color_block_size, y1)]
            rgb = tuple(int(c) for c in center)
            draw.rectangle(shape, fill=rgb)

            hex_value = "#{:02X}{:02X}{:02X}".format(*rgb)
            percentage = cp["percentage"]

            writer.writerow({
                "Color Number": i + 1,
                "RGB": rgb,
                "Hex": hex_value,
                "HTML": hex_value,
                "Percentage": f"{percentage:.2f}%",
            })

            text_position = (spacing + color_block_size + spacing, y0 + text_spacing)
            draw.text(text_position, f"#{i + 1}", fill="black", font=font)

            rgb_text_position = (spacing + color_block_size + spacing, y0 + text_spacing + 20)
            draw.text(rgb_text_position, f"RGB: {rgb}", fill="black", font=font)

            hex_text_position = (spacing + color_block_size + spacing, y0 + text_spacing + 40)
            draw.text(hex_text_position, f"Hex: {hex_value}", fill="black", font=font)

            bar_x0 = spacing + color_block_size + spacing + 300
            bar_y0 = y0 + (color_block_size - bar_height) // 2
            bar_x1 = bar_x0 + (percentage / 100) * bar_max_width
            draw.rectangle([(bar_x0, bar_y0), (bar_x1, bar_y0 + bar_height)], fill=rgb)

            bar_border_shape = [
                (bar_x0, bar_y0),
                (bar_x0 + bar_max_width, bar_y0 + bar_height),
            ]
            draw.rectangle(bar_border_shape, outline="black", width=2)

            percentage_text = f"{percentage:.2f}%"
            bbox = draw.textbbox((0, 0), percentage_text, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]

            text_x = bar_x1 + percentage_offset
            text_y = bar_y0 + (bar_height - text_height) // 2
            draw.text((text_x, text_y), percentage_text, fill="black", font=font)

    palette_image.save(palette_image_path)
    logger.info("Palette saved: %s", palette_image_path)
