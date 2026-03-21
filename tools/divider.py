"""Splits a finished PBN image into overlapping A4-sized printable pages."""

import argparse
import math
import os

from PIL import Image, ImageDraw


def calculate_extended_a4_rectangles(
    orig_size,
    a4_width_mm=210,
    a4_height_mm=297,
    target_width=700,
    target_height=1000,
    overlap_mm=10.0,
):
    orig_w, orig_h = orig_size

    scale_x = orig_w / float(target_width)
    scale_y = orig_h / float(target_height)
    scale = min(scale_x, scale_y)

    a4_w_px = int(a4_width_mm * scale)
    a4_h_px = int(a4_height_mm * scale)
    overlap_px = int(overlap_mm * scale)

    if a4_w_px <= 0 or a4_h_px <= 0:
        print("Error: scaled A4 is too small for any rectangle.")
        return []

    bounded_w = orig_w + 2 * overlap_px
    bounded_h = orig_h + 2 * overlap_px

    step_x = a4_w_px - overlap_px
    step_y = a4_h_px - overlap_px

    if step_x <= 0 or step_y <= 0:
        print("Error: overlap is too large, negative step size.")
        return []

    num_cols = math.ceil((bounded_w - a4_w_px) / float(step_x)) + 1
    num_rows = math.ceil((bounded_h - a4_h_px) / float(step_y)) + 1

    total_step_x = step_x * (num_cols - 1)
    total_step_y = step_y * (num_rows - 1)
    leftover_w = bounded_w - (a4_w_px + total_step_x)
    leftover_h = bounded_h - (a4_h_px + total_step_y)

    margin_x = leftover_w / 2.0 if num_cols > 1 else (bounded_w - a4_w_px) / 2.0
    margin_y = leftover_h / 2.0 if num_rows > 1 else (bounded_h - a4_h_px) / 2.0

    rectangles = []
    for row in range(int(num_rows)):
        for col in range(int(num_cols)):
            x1 = margin_x + col * step_x
            y1 = margin_y + row * step_y
            x2 = x1 + a4_w_px
            y2 = y1 + a4_h_px

            real_x1 = x1 - overlap_px
            real_y1 = y1 - overlap_px
            real_x2 = x2 - overlap_px
            real_y2 = y2 - overlap_px

            rectangles.append((int(real_x1), int(real_y1), int(real_x2), int(real_y2)))
    return rectangles


def draw_rectangles_with_offset(image, rectangles, offset=(0, 0), outline=(255, 0, 0), width=2):
    draw = ImageDraw.Draw(image)
    ox, oy = offset
    for (x1, y1, x2, y2) in rectangles:
        draw.rectangle((x1 + ox, y1 + oy, x2 + ox, y2 + oy), outline=outline, width=width)
    return image


def _save_image(img, path):
    _, ext = os.path.splitext(path)
    ext = ext.lower()
    kwargs = {}
    fmt = None

    if ext in (".jpg", ".jpeg"):
        fmt = "JPEG"
        kwargs["quality"] = 100
        kwargs["subsampling"] = 0
    elif ext == ".png":
        fmt = "PNG"
        kwargs["compress_level"] = 0
        kwargs["optimize"] = False

    try:
        if fmt:
            img.save(path, format=fmt, **kwargs)
        else:
            img.save(path, **kwargs)
    except Exception as e:
        print(f"Error saving '{path}': {e}")


def process_image(
    image_path,
    output_path,
    target_width=700,
    target_height=1000,
    a4_width_mm=210,
    a4_height_mm=297,
    overlap_mm=5.0,
    border_px=10,
):
    if not os.path.isfile(image_path):
        print(f"Error: '{image_path}' does not exist.")
        return

    try:
        orig_img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Error: Unable to open image. {e}")
        return

    orig_w, orig_h = orig_img.size
    print(f"Original image size = {orig_w} x {orig_h}")

    rectangles = calculate_extended_a4_rectangles(
        orig_size=(orig_w, orig_h),
        a4_width_mm=a4_width_mm,
        a4_height_mm=a4_height_mm,
        target_width=target_width,
        target_height=target_height,
        overlap_mm=overlap_mm,
    )
    if not rectangles:
        print("No A4 rectangles were generated. Exiting.")
        return

    print(f"Number of A4 rectangles: {len(rectangles)}")

    scale = min(orig_w / float(target_width), orig_h / float(target_height))
    overlap_px = int(overlap_mm * scale)

    final_w = orig_w + 2 * (border_px + overlap_px)
    final_h = orig_h + 2 * (border_px + overlap_px)
    padded = Image.new("RGB", (final_w, final_h), color=(255, 255, 255))

    offset_x = border_px + overlap_px
    offset_y = border_px + overlap_px
    padded.paste(orig_img, (offset_x, offset_y))

    dr = ImageDraw.Draw(padded)
    border_rect = (offset_x, offset_y, offset_x + orig_w, offset_y + orig_h)
    dr.rectangle(border_rect, outline=(0, 0, 0), width=2)

    base_padded = padded.copy()

    draw_rectangles_with_offset(
        padded, rectangles, offset=(offset_x, offset_y), outline=(255, 0, 0), width=2,
    )

    base, ext = os.path.splitext(output_path)
    page_num = 1
    for (x1, y1, x2, y2) in rectangles:
        crop_box = (x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y)
        chunk = base_padded.crop(crop_box)
        chunk_path = f"{base}_page{page_num}{ext}"
        _save_image(chunk, chunk_path)
        print(f"Saved page #{page_num} => '{chunk_path}'")
        page_num += 1

    print(f"Saving final annotated image => '{output_path}'")
    _save_image(padded, output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Split a PBN image into overlapping A4 pages for printing.",
    )
    parser.add_argument("-i", "--input_image", required=True, help="Path to the input image.")
    parser.add_argument("-o", "--output", required=True,
                        help="Output path for the annotated image.")
    parser.add_argument("--target_width", type=int, default=700)
    parser.add_argument("--target_height", type=int, default=1000)
    parser.add_argument("--a4_width_mm", type=int, default=210)
    parser.add_argument("--a4_height_mm", type=int, default=297)
    parser.add_argument("--overlap_mm", type=float, default=5.0)
    parser.add_argument("--border_px", type=int, default=50)

    args = parser.parse_args()
    process_image(
        image_path=args.input_image,
        output_path=args.output,
        target_width=args.target_width,
        target_height=args.target_height,
        a4_width_mm=args.a4_width_mm,
        a4_height_mm=args.a4_height_mm,
        overlap_mm=args.overlap_mm,
        border_px=args.border_px,
    )


if __name__ == "__main__":
    main()
