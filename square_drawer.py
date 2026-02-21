from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

TARGET_W_CM = 70
TARGET_H_CM = 100
TARGET_RATIO = TARGET_W_CM / TARGET_H_CM  # 0.7

def crop_to_7_10(img: Image.Image) -> Image.Image:
    """
    Crop to 7:10.
    - If image is too tall (w/h < 0.7): crop FROM THE BOTTOM (keep the top).
    - If image is too wide (w/h > 0.7): crop left/right equally (center crop),
      because bottom-cropping cannot fix a too-wide image.
    """
    w, h = img.size
    r = w / h

    if abs(r - TARGET_RATIO) < 1e-6:
        return img

    if r < TARGET_RATIO:
        # Too tall -> crop height (from bottom)
        new_h = int(round(w / TARGET_RATIO))  # w / (w/h) target => h = w / r_target
        if new_h > h:
            # Can't crop to bigger height; return original
            return img
        # Keep top, remove bottom
        return img.crop((0, 0, w, new_h))

    else:
        # Too wide -> crop width (center crop)
        new_w = int(round(h * TARGET_RATIO))
        if new_w > w:
            return img
        left = (w - new_w) // 2
        return img.crop((left, 0, left + new_w, h))

def draw_cm_grid(img: Image.Image, cols=70, rows=100, line_width=1) -> Image.Image:
    """
    Draw a grid representing 1cm x 1cm squares on a 70x100cm canvas:
    - cols = 70 vertical cells => 71 vertical lines
    - rows = 100 horizontal cells => 101 horizontal lines
    """
    # Work in RGB for drawing
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)

    w, h = out.size
    dx = w / cols
    dy = h / rows

    # Draw vertical lines
    for i in range(cols + 1):
        x = int(round(i * dx))
        draw.line([(x, 0), (x, h)], fill=(255, 255, 255), width=line_width)

    # Draw horizontal lines
    for j in range(rows + 1):
        y = int(round(j * dy))
        draw.line([(0, y), (w, y)], fill=(255, 255, 255), width=line_width)

    return out

def main(image_path: str):
    img = Image.open(image_path)
    cropped = crop_to_7_10(img)
    gridded = draw_cm_grid(cropped, cols=70, rows=100, line_width=1)

    plt.figure(figsize=(8, 10))
    plt.imshow(gridded)
    plt.axis("off")
    plt.title("Cropped to 7:10 and overlaid 1cm grid for 70x100cm canvas")
    plt.show()

if __name__ == "__main__":
    # Change this to your file path
    main("/home/john/paintbynumbersgenerator/demopython3_8_fix_skin_color/results-fixthinbar2/GS1-zoom-2.0/colors40/kmeans_image_zm2p0_sc10p0_msf10p0_sig0p1_thr0p1_clr40.png")
