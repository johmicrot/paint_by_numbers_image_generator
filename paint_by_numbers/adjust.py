"""Saturation, contrast and brightness boost applied to the photo before anything else.

A flat-colour painting gives every patch one paint, and a limited palette
shares paints between surfaces: orange fur and the white hairs in it become
one beige, brown leather borrows a grey, white fur in shade takes the grey of
something else. Lifting saturation and contrast first pulls those colours
apart, so the palette keeps them apart, and lifting brightness turns white
fur that the photo shows in shade, as a mid grey, light again. Every later
step, and the fidelity score, works from the adjusted photo.
"""

import warnings

import numpy as np
from skimage import color

# Linear sRGB (D65) from CIE XYZ: the inverse of the matrix skimage uses for rgb2xyz.
_RGB_FROM_XYZ = np.linalg.inv(np.array([
    [0.412453, 0.357580, 0.180423],
    [0.212671, 0.715160, 0.072169],
    [0.019334, 0.119193, 0.950227],
]))
_BLOCK_PIXELS = 1_000_000


def contrast_curve(lightness: np.ndarray, contrast: float) -> np.ndarray:
    """S-curve on CIELAB lightness (0 to 100).

    Black, mid grey and white stay where they are and the slope at mid grey is
    *contrast*, so values above 1 lift light tones and deepen dark ones without
    clipping either end.
    """
    x = np.clip(lightness / 100.0, 0.0, 1.0)
    up, down = x ** contrast, (1.0 - x) ** contrast
    return 100.0 * up / (up + down)


def brightness_curve(lightness: np.ndarray, brightness: float) -> np.ndarray:
    """Gamma curve on CIELAB lightness (0 to 100).

    Black and white stay where they are and everything between is lifted for
    values above 1, mid tones the most: at 1.3 a lightness of 58 becomes 66.
    """
    return 100.0 * np.clip(lightness / 100.0, 0.0, 1.0) ** (1.0 / brightness)


def _lab_to_rgb_in_gamut(lab: np.ndarray) -> np.ndarray:
    """CIELAB -> uint8 sRGB. A colour too saturated for sRGB is pulled towards
    the grey of the same lightness until it fits, which keeps its lightness and
    very nearly its hue; clipping each channel instead would shift both."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xyz = color.lab2xyz(lab)
    linear = xyz @ _RGB_FROM_XYZ.T
    grey = xyz[..., 1:2]                       # luminance: the grey with the same lightness
    offset = linear - grey
    with np.errstate(divide="ignore", invalid="ignore"):
        fit_high = np.where(linear > 1.0, (1.0 - grey) / offset, 1.0)
        fit_low = np.where(linear < 0.0, -grey / offset, 1.0)
    keep = np.clip(np.minimum(fit_high, fit_low).min(axis=-1, keepdims=True), 0.0, 1.0)
    linear = np.clip(grey + keep * offset, 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def adjust_colors(image: np.ndarray, saturation: float = 1.0, contrast: float = 1.0,
                  brightness: float = 1.0) -> np.ndarray:
    """Boost *image* ((H, W, 3) uint8 RGB) and return an image of the same kind.

    saturation : multiplies CIELAB chroma; hue and lightness are kept
    contrast   : S-curve on lightness, see contrast_curve
    brightness : gamma curve on lightness, applied before the contrast curve,
                 see brightness_curve

    With all three at 1 the image is returned as it is.
    """
    if saturation == 1.0 and contrast == 1.0 and brightness == 1.0:
        return image
    out = np.empty_like(image)
    rows = max(1, _BLOCK_PIXELS // image.shape[1])
    for y in range(0, image.shape[0], rows):
        lab = color.rgb2lab(image[y:y + rows])
        if brightness != 1.0:
            lab[..., 0] = brightness_curve(lab[..., 0], brightness)
        if contrast != 1.0:
            lab[..., 0] = contrast_curve(lab[..., 0], contrast)
        if saturation != 1.0:
            lab[..., 1:] *= saturation
        out[y:y + rows] = _lab_to_rgb_in_gamut(lab)
    return out
