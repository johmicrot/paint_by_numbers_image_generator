"""Shared utilities: timing, parameter formatting, font loading."""

import logging
import time
from contextlib import ContextDecorator

import numpy as np
from PIL import ImageFont

logger = logging.getLogger(__name__)

_FONT_CANDIDATES = [
    "DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "Arial Bold.ttf",
    "arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


class Timer(ContextDecorator):
    """Context manager / decorator that logs elapsed time for a named step."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        elapsed = time.perf_counter() - self.start
        logger.info("%s done (%.2fs)", self.name, elapsed)


def format_param(value) -> str:
    """Convert a numeric parameter to a filename-safe string (dots -> 'p')."""
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return str(value).replace(".", "p")
    if isinstance(value, (list, np.ndarray)):
        return "-".join(map(str, value))
    return str(value)


def load_font(size: float) -> ImageFont.FreeTypeFont:
    """Load a bold TrueType font at *size* px, falling back to Pillow's default."""
    size = max(1, int(round(size)))
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no size argument
        return ImageFont.load_default()
