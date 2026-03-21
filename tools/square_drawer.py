"""Overlays a 1 cm grid for a 70x100 cm canvas on a cropped image."""

import argparse

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

TARGET_W_CM = 70
TARGET_H_CM = 100
TARGET_RATIO = TARGET_W_CM / TARGET_H_CM  # 0.7


def crop_to_7_10(img: Image.Image) -> Image.Image:
    """Crop to 7:10 aspect ratio.

    Too tall -> crop from the bottom (keep the top).
    Too wide -> center crop horizontally.
    """
    w, h = img.size
    r = w / h

    if abs(r - TARGET_RATIO) < 1e-6:
        return img

    if r < TARGET_RATIO:
        new_h = int(round(w / TARGET_RATIO))
        if new_h > h:
            return img
        return img.crop((0, 0, w, new_h))
    else:
        new_w = int(round(h * TARGET_RATIO))
        if new_w > w:
            return img
        left = (w - new_w) // 2
        return img.crop((left, 0, left + new_w, h))


def draw_cm_grid(img: Image.Image, cols=70, rows=100, line_width=1) -> Image.Image:
    """Draw a 1cm grid on the image."""
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    dx = w / cols
    dy = h / rows

    for i in range(cols + 1):
        x = int(round(i * dx))
        draw.line([(x, 0), (x, h)], fill=(255, 255, 255), width=line_width)
    for j in range(rows + 1):
        y = int(round(j * dy))
        draw.line([(0, y), (w, y)], fill=(255, 255, 255), width=line_width)

    return out


def main():
    parser = argparse.ArgumentParser(description="Preview 1cm grid overlay on a 70x100cm canvas.")
    parser.add_argument("image", help="Path to the input image.")
    args = parser.parse_args()

    img = Image.open(args.image)
    cropped = crop_to_7_10(img)
    gridded = draw_cm_grid(cropped, cols=70, rows=100, line_width=1)

    plt.figure(figsize=(8, 10))
    plt.imshow(gridded)
    plt.axis("off")
    plt.title("Cropped to 7:10 with 1cm grid for 70x100cm canvas")
    plt.show()


if __name__ == "__main__":
    main()
