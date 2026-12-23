"""Convert between hex, RGB and HSL colors and compute WCAG contrast ratios."""

from __future__ import annotations

import math
import re
from typing import Tuple

RGB = Tuple[int, int, int]
HSL = Tuple[float, float, float]

_HEX_RE = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})")


def _check_rgb(rgb: object) -> RGB:
    if not isinstance(rgb, (tuple, list)) or len(rgb) != 3:
        raise ValueError("RGB must be a sequence of three integers")
    for c in rgb:
        if isinstance(c, bool) or not isinstance(c, int):
            raise ValueError(f"RGB component must be an int: {c!r}")
        if not 0 <= c <= 255:
            raise ValueError(f"RGB component out of range 0..255: {c}")
    return (rgb[0], rgb[1], rgb[2])


def _check_num(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number: {value!r}")
    v = float(value)
    if math.isnan(v) or not low <= v <= high:
        raise ValueError(f"{name} out of range {low:g}..{high:g}: {value!r}")
    return v


def hex_to_rgb(value: str) -> RGB:
    """Parse '#RGB' or '#RRGGBB' into an (r, g, b) tuple."""
    if not isinstance(value, str) or not _HEX_RE.fullmatch(value):
        raise ValueError(f"invalid hex color: {value!r}")
    digits = value[1:]
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))


def rgb_to_hex(rgb: RGB) -> str:
    """Format an RGB tuple as lowercase '#rrggbb'."""
    r, g, b = _check_rgb(rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def rgb_to_hsl(rgb: RGB) -> HSL:
    """Convert RGB to (hue 0..360, saturation 0..100, lightness 0..100), rounded to 2 places."""
    r, g, b = (c / 255 for c in _check_rgb(rgb))
    hi, lo = max(r, g, b), min(r, g, b)
    light = (hi + lo) / 2
    delta = hi - lo
    if delta == 0:
        return (0.0, 0.0, round(light * 100, 2))
    sat = delta / (1 - abs(2 * light - 1))
    if hi == r:
        hue = ((g - b) / delta) % 6
    elif hi == g:
        hue = (b - r) / delta + 2
    else:
        hue = (r - g) / delta + 4
    hue = round(hue * 60, 2) % 360
    return (float(hue), round(sat * 100, 2), round(light * 100, 2))


def hsl_to_rgb(hsl: HSL) -> RGB:
    """Convert (h 0..360, s 0..100, l 0..100) to an RGB tuple."""
    if not isinstance(hsl, (tuple, list)) or len(hsl) != 3:
        raise ValueError("HSL must be a sequence of three numbers")
    h = _check_num(hsl[0], "hue", 0, 360) % 360
    s = _check_num(hsl[1], "saturation", 0, 100) / 100
    light = _check_num(hsl[2], "lightness", 0, 100) / 100
    c = (1 - abs(2 * light - 1)) * s
    x = c * (1 - abs((h / 60) % 2 - 1))
    m = light - c / 2
    sector = int(h // 60)
    r, g, b = [(c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x)][sector]
    return (
        round((r + m) * 255),
        round((g + m) * 255),
        round((b + m) * 255),
    )


def hex_to_hsl(value: str) -> HSL:
    return rgb_to_hsl(hex_to_rgb(value))


def hsl_to_hex(hsl: HSL) -> str:
    return rgb_to_hex(hsl_to_rgb(hsl))


def relative_luminance(rgb: RGB) -> float:
    """WCAG 2.x relative luminance of an sRGB color."""
    def lin(c: int) -> float:
        v = c / 255
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = _check_rgb(rgb)
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast_ratio(first: RGB, second: RGB) -> float:
    """WCAG contrast ratio (1..21), not rounded; order independent."""
    a, b = relative_luminance(first), relative_luminance(second)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


def contrast_ratio_hex(first: str, second: str) -> float:
    return contrast_ratio(hex_to_rgb(first), hex_to_rgb(second))
