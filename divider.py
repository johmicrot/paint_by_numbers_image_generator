import math
import os
import argparse
from PIL import Image, ImageDraw


def calculate_extended_a4_rectangles(
        orig_size,
        a4_width_mm=210,
        a4_height_mm=297,
        target_width=700,
        target_height=1000,
        overlap_mm=10.0
):
    """
    Calculates A4 rectangles in a coordinate system that is extended beyond
    the original image by 'overlap_px' on all sides. This lets the A4 boxes
    spill into the margin so that the entire image is covered.

    Changes:
      - Uses math.ceil instead of math.floor when computing the number of
        columns and rows so that the red boxes fully cover the extended region.
    """
    orig_w, orig_h = orig_size

    # 1) Compute scale factor from original dimensions to reference dimensions.
    scale_x = orig_w / float(target_width)
    scale_y = orig_h / float(target_height)
    scale = min(scale_x, scale_y)

    # 2) Convert A4 dimensions and overlap from mm to pixels.
    a4_w_px = int(a4_width_mm * scale)
    a4_h_px = int(a4_height_mm * scale)
    overlap_px = int(overlap_mm * scale)

    if a4_w_px <= 0 or a4_h_px <= 0:
        print("Error: scaled A4 is too small for any rectangle.")
        return []

    # 4) Define the bounding region (extended by overlap_px on each side).
    bounded_w = orig_w + 2 * overlap_px
    bounded_h = orig_h + 2 * overlap_px

    # 5) The step between rectangles (allowing overlap).
    step_x = a4_w_px - overlap_px
    step_y = a4_h_px - overlap_px

    if step_x <= 0 or step_y <= 0:
        print("Error: overlap is too large, negative step size.")
        return []

    # 6) Compute how many columns and rows are needed to cover the bounding region.
    # Use math.ceil to ensure the entire region (and therefore the original image) is covered.
    num_cols = math.ceil((bounded_w - a4_w_px) / float(step_x)) + 1
    num_rows = math.ceil((bounded_h - a4_h_px) / float(step_y)) + 1

    # 7) Distribute leftover space as margins.
    total_step_x = step_x * (num_cols - 1)
    total_step_y = step_y * (num_rows - 1)
    leftover_w = bounded_w - (a4_w_px + total_step_x)
    leftover_h = bounded_h - (a4_h_px + total_step_y)

    margin_x = leftover_w / 2.0 if num_cols > 1 else (bounded_w - a4_w_px) / 2.0
    margin_y = leftover_h / 2.0 if num_rows > 1 else (bounded_h - a4_h_px) / 2.0

    # 8) Compute each rectangle in local coordinates, then shift them.
    rectangles = []
    for row in range(int(num_rows)):
        for col in range(int(num_cols)):
            x1 = margin_x + col * step_x
            y1 = margin_y + row * step_y
            x2 = x1 + a4_w_px
            y2 = y1 + a4_h_px

            # Shift so that the bounding region's (0,0) maps to (-overlap_px, -overlap_px)
            real_x1 = x1 - overlap_px
            real_y1 = y1 - overlap_px
            real_x2 = x2 - overlap_px
            real_y2 = y2 - overlap_px

            rectangles.append((int(real_x1), int(real_y1), int(real_x2), int(real_y2)))
    return rectangles


def draw_rectangles_with_offset(
    image,
    rectangles,
    offset=(0, 0),
    outline=(255, 0, 0),
    width=2
):
    """
    Draw each rectangle (in 'original' extended coords) onto 'image',
    shifted by 'offset' to place them properly on the padded canvas.
    """
    draw = ImageDraw.Draw(image)
    ox, oy = offset
    for (x1, y1, x2, y2) in rectangles:
        draw.rectangle(
            (x1 + ox, y1 + oy, x2 + ox, y2 + oy),
            outline=outline, width=width
        )
    return image
def process_image(
    image_path,
    output_path,
    target_width=700,
    target_height=1000,
    a4_width_mm=210,
    a4_height_mm=297,
    overlap_mm=5.0,
    border_px=10
):
    """
    1) Open the original image.
    2) Compute A4 rectangles that extend beyond the image by overlap_mm.
    3) Create a final padded canvas large enough for the original image plus padding.
       (Padding is determined by border_px and the pixel-equivalent of overlap_mm.)
    4) Paste the original image so that (0,0) aligns with (border_px + overlap_px, border_px + overlap_px).
    5) Draw a black border around the original image region.
    6) Save a copy of the padded canvas (without red rectangles) for later cropping.
    7) Draw the extended red A4 rectangles (offset accordingly) on the padded canvas.
    8) Crop each rectangle from the saved copy (without red lines) and save each chunk.
    9) Save the final annotated image (with red rectangles).
    """
    import os
    from PIL import Image, ImageDraw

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

    # 2) Compute the red rectangles.
    rectangles = calculate_extended_a4_rectangles(
        orig_size=(orig_w, orig_h),
        a4_width_mm=a4_width_mm,
        a4_height_mm=a4_height_mm,
        target_width=target_width,
        target_height=target_height,
        overlap_mm=overlap_mm
    )
    if not rectangles:
        print("No A4 rectangles were generated. Exiting.")
        return

    print(f"Number of A4 rectangles: {len(rectangles)}")

    # Convert overlap_mm to pixels (using the same scale).
    scale = min(orig_w / float(target_width), orig_h / float(target_height))
    overlap_px = int(overlap_mm * scale)

    # 3) Create the final padded canvas.
    final_w = orig_w + 2 * (border_px + overlap_px)
    final_h = orig_h + 2 * (border_px + overlap_px)
    padded = Image.new("RGB", (final_w, final_h), color=(255, 255, 255))

    # 4) Paste the original image at (border_px + overlap_px, border_px + overlap_px).
    offset_x = border_px + overlap_px
    offset_y = border_px + overlap_px
    padded.paste(orig_img, (offset_x, offset_y))

    # 5) Draw a black border around the original image region.
    dr = ImageDraw.Draw(padded)
    border_rect = (offset_x, offset_y, offset_x + orig_w, offset_y + orig_h)
    dr.rectangle(border_rect, outline=(0, 0, 0), width=2)

    # 6) Save a copy of the padded canvas (without red rectangles)
    # This copy will be used for cropping individual pages.
    base_padded = padded.copy()

    # 7) Draw the extended red A4 rectangles on the padded canvas.
    draw_rectangles_with_offset(padded, rectangles, offset=(offset_x, offset_y), outline=(255, 0, 0), width=2)

    # 8) Crop each rectangle from the saved base_padded image (without red rectangles) and save them.
    base, ext = os.path.splitext(output_path)
    page_num = 1
    for (x1, y1, x2, y2) in rectangles:
        crop_box = (x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y)
        chunk = base_padded.crop(crop_box)
        chunk_path = f"{base}_page{page_num}{ext}"
        _save_image(chunk, chunk_path)
        print(f"Saved page #{page_num} => '{chunk_path}'")
        page_num += 1

    # 9) Save the final annotated image (with red rectangles).
    print(f"Saving final annotated image => '{output_path}'")
    _save_image(padded, output_path)


def _save_image(img, path):
    """
    Save 'img' to 'path' with sensible format defaults:
      - PNG => compress_level=0, no lossy compression
      - JPEG => quality=100, no subsampling
      - else => let Pillow guess
    """
    _, ext = os.path.splitext(path)
    ext = ext.lower()
    kwargs = {}
    fmt = None

    if ext in ('.jpg', '.jpeg'):
        fmt = 'JPEG'
        kwargs['quality'] = 100
        kwargs['subsampling'] = 0
    elif ext == '.png':
        fmt = 'PNG'
        kwargs['compress_level'] = 0
        kwargs['optimize'] = False

    try:
        if fmt:
            img.save(path, format=fmt, **kwargs)
        else:
            # Let Pillow guess from extension
            img.save(path, **kwargs)
    except Exception as e:
        print(f"Error saving '{path}': {e}")


def main():
    parser = argparse.ArgumentParser(description="""
        Compute scaled, overlapping A4 rectangles based on the original image size,
        allowing them to extend beyond the image edges into the padding by 'overlap_mm'.
        Then draw them on a padded canvas and save each rectangle as its own file,
        plus one final annotated image.
    """)
    parser.add_argument("-i", "--input_image", required=True, help="Path to the input image.")
    parser.add_argument("-o", "--output", required=True,
                        help="Output path for the annotated image. A4 chunks are saved as <output>_pageN.ext.")
    parser.add_argument("--target_width", type=int, default=700,
                        help="Reference width for scaling (default=700).")
    parser.add_argument("--target_height", type=int, default=1000,
                        help="Reference height for scaling (default=1000).")
    parser.add_argument("--a4_width_mm", type=int, default=210,
                        help="A4 width in mm (default=210).")
    parser.add_argument("--a4_height_mm", type=int, default=297,
                        help="A4 height in mm (default=297).")
    parser.add_argument("--overlap_mm", type=float, default=5.0,
                        help="Desired overlap in mm (default=10). This also controls how far rectangles can extend beyond the original image.")
    parser.add_argument("--border_px", type=int, default=50,
                        help="Padding around the original image in pixels (default=50).")

    args = parser.parse_args()
    process_image(
        image_path=args.input_image,
        output_path=args.output,
        target_width=args.target_width,
        target_height=args.target_height,
        a4_width_mm=args.a4_width_mm,
        a4_height_mm=args.a4_height_mm,
        overlap_mm=args.overlap_mm,
        border_px=args.border_px
    )

if __name__ == "__main__":
    main()
