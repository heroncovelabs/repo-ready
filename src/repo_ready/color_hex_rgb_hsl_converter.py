"""Convert between hex strings, RGB tuples and HSL values; WCAG contrast.

RGB is a tuple of three ints in 0..255.  HSL is ``(h, s, l)`` with hue in
degrees ``[0, 360)`` and saturation/lightness in percent ``[0, 100]``.
Invalid input raises :class:`ColorError` (a ``ValueError``).
"""

from __future__ import annotations

import math
import re
from typing import Tuple

__all__ = ["ColorError", "hex_to_rgb", "rgb_to_hex", "rgb_to_hsl",
           "hsl_to_rgb", "hex_to_hsl", "hsl_to_hex",
           "relative_luminance", "contrast_ratio"]

RGB = Tuple[int, int, int]
HSL = Tuple[float, float, float]

_HEX_RE = re.compile(r"#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6})")


class ColorError(ValueError):
    """Raised for malformed or out-of-range color input."""


def _check_rgb(rgb: object) -> RGB:
    if not isinstance(rgb, (tuple, list)) or len(rgb) != 3:
        raise ColorError("RGB must be a sequence of three integers")
    for c in rgb:
        if isinstance(c, bool) or not isinstance(c, int):
            raise ColorError(f"RGB component must be an int: {c!r}")
        if not 0 <= c <= 255:
            raise ColorError(f"RGB component out of range 0..255: {c}")
    return (rgb[0], rgb[1], rgb[2])


def _check_num(value: object, name: str, low: float, high: float,
               high_inclusive: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ColorError(f"{name} must be a number: {value!r}")
    v = float(value)
    if math.isnan(v) or math.isinf(v):
        raise ColorError(f"{name} must be finite")
    if v < low or v > high or (not high_inclusive and v >= high):
        raise ColorError(f"{name} out of range: {value}")
    return v


def _check_hsl(hsl: object) -> HSL:
    if not isinstance(hsl, (tuple, list)) or len(hsl) != 3:
        raise ColorError("HSL must be a sequence of three numbers")
    h = _check_num(hsl[0], "hue", 0, 360)
    if h == 360.0:
        h = 0.0
    s = _check_num(hsl[1], "saturation", 0, 100)
    lt = _check_num(hsl[2], "lightness", 0, 100)
    return (h, s, lt)


def hex_to_rgb(value: str) -> RGB:
    """Parse ``#RGB`` or ``#RRGGBB`` (case-insensitive) into an RGB tuple."""
    if not isinstance(value, str) or not _HEX_RE.fullmatch(value):
        raise ColorError(f"invalid hex color: {value!r}")
    digits = value[1:]
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))


def rgb_to_hex(rgb: RGB) -> str:
    """Format RGB as lowercase ``#rrggbb``."""
    r, g, b = _check_rgb(rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def rgb_to_hsl(rgb: RGB) -> HSL:
    """Convert RGB to HSL, rounded to 2 decimals."""
    r, g, b = (c / 255 for c in _check_rgb(rgb))
    mx, mn = max(r, g, b), min(r, g, b)
    lt = (mx + mn) / 2
    d = mx - mn
    if d == 0:
        h = s = 0.0
    else:
        s = d / (1 - abs(2 * lt - 1))
        if mx == r:
            h = 60 * (((g - b) / d) % 6)
        elif mx == g:
            h = 60 * ((b - r) / d + 2)
        else:
            h = 60 * ((r - g) / d + 4)
    h = round(h, 2) % 360 if round(h, 2) != 360 else 0.0
    return (float(h), round(s * 100, 2), round(lt * 100, 2))


def hsl_to_rgb(hsl: HSL) -> RGB:
    """Convert HSL (degrees, percent, percent) to RGB."""
    h, s, lt = _check_hsl(hsl)
    s /= 100
    lt /= 100
    c = (1 - abs(2 * lt - 1)) * s
    hp = h / 60
    x = c * (1 - abs(hp % 2 - 1))
    table = [(c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x)]
    r1, g1, b1 = table[min(int(hp), 5)]
    m = lt - c / 2
    return (
        min(255, max(0, int(math.floor((r1 + m) * 255 + 0.5)))),
        min(255, max(0, int(math.floor((g1 + m) * 255 + 0.5)))),
        min(255, max(0, int(math.floor((b1 + m) * 255 + 0.5)))),
    )


def hex_to_hsl(value: str) -> HSL:
    return rgb_to_hsl(hex_to_rgb(value))


def hsl_to_hex(hsl: HSL) -> str:
    return rgb_to_hex(hsl_to_rgb(hsl))


def relative_luminance(rgb: RGB) -> float:
    """WCAG 2.x relative luminance of an sRGB color (0.0..1.0)."""
    def lin(c: int) -> float:
        v = c / 255
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(c) for c in _check_rgb(rgb))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(first: RGB, second: RGB) -> float:
    """WCAG contrast ratio (1.0..21.0), unrounded; symmetric in arguments."""
    a, b = relative_luminance(first), relative_luminance(second)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)
