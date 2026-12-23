"""Convert between hex strings, RGB tuples and HSL values; WCAG contrast.

RGB is a tuple of ints 0..255. HSL is ``(h, s, l)`` with ``h`` in degrees
``[0, 360)`` and ``s``/``l`` in percent ``[0, 100]``.
"""

from __future__ import annotations

import re
from typing import Tuple

RGB = Tuple[int, int, int]
HSL = Tuple[float, float, float]

_HEX_RE = re.compile(r"#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6})")


class ColorError(ValueError):
    """Raised for any invalid colour input."""


def _check_rgb(rgb: object) -> RGB:
    if not isinstance(rgb, (tuple, list)) or len(rgb) != 3:
        raise ColorError("rgb must be a sequence of three integers")
    for c in rgb:
        if isinstance(c, bool) or not isinstance(c, int):
            raise ColorError(f"rgb component must be an int: {c!r}")
        if not 0 <= c <= 255:
            raise ColorError(f"rgb component out of range 0..255: {c}")
    return (rgb[0], rgb[1], rgb[2])


def _check_number(value: object, name: str, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ColorError(f"{name} must be a number: {value!r}")
    v = float(value)
    if v != v or not 0 <= v <= hi:
        raise ColorError(f"{name} out of range 0..{hi:g}: {value!r}")
    return v


def hex_to_rgb(value: str) -> RGB:
    """Parse ``#RGB`` or ``#RRGGBB`` (case-insensitive) into an RGB tuple."""
    if not isinstance(value, str) or _HEX_RE.fullmatch(value) is None:
        raise ColorError(f"invalid hex color: {value!r}")
    digits = value[1:]
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))


def rgb_to_hex(rgb: RGB) -> str:
    """Format an RGB tuple as lowercase ``#rrggbb``."""
    r, g, b = _check_rgb(rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def rgb_to_hsl(rgb: RGB) -> HSL:
    """Convert RGB to HSL (hue degrees, saturation %, lightness %)."""
    r, g, b = (c / 255 for c in _check_rgb(rgb))
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    lig = (mx + mn) / 2
    if d == 0:
        return (0.0, 0.0, lig * 100)
    s = d / (1 - abs(2 * lig - 1))
    if mx == r:
        h = ((g - b) / d) % 6
    elif mx == g:
        h = (b - r) / d + 2
    else:
        h = (r - g) / d + 4
    return ((h * 60) % 360, min(s * 100, 100.0), min(lig * 100, 100.0))


def hsl_to_rgb(hsl: HSL) -> RGB:
    """Convert HSL (hue in [0, 360], s/l in [0, 100]) to RGB."""
    if not isinstance(hsl, (tuple, list)) or len(hsl) != 3:
        raise ColorError("hsl must be a sequence of three numbers")
    h = _check_number(hsl[0], "hue", 360)
    s = _check_number(hsl[1], "saturation", 100) / 100
    lig = _check_number(hsl[2], "lightness", 100) / 100
    h %= 360
    c = (1 - abs(2 * lig - 1)) * s
    x = c * (1 - abs((h / 60) % 2 - 1))
    m = lig - c / 2
    sector = int(h // 60)
    r, g, b = (
        (c, x, 0.0),
        (x, c, 0.0),
        (0.0, c, x),
        (0.0, x, c),
        (x, 0.0, c),
        (c, 0.0, x),
    )[sector]
    return (
        round((r + m) * 255),
        round((g + m) * 255),
        round((b + m) * 255),
    )


def hex_to_hsl(value: str) -> HSL:
    return rgb_to_hsl(hex_to_rgb(value))


def hsl_to_hex(hsl: HSL) -> str:
    return rgb_to_hex(hsl_to_rgb(hsl))


def _linear(channel: int) -> float:
    c = channel / 255
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def relative_luminance(rgb: RGB) -> float:
    """WCAG 2.x relative luminance in [0, 1]."""
    r, g, b = _check_rgb(rgb)
    return 0.2126 * _linear(r) + 0.7152 * _linear(g) + 0.0722 * _linear(b)


def contrast_ratio(first: RGB, second: RGB) -> float:
    """WCAG contrast ratio in [1, 21], unrounded and order-independent."""
    la, lb = relative_luminance(first), relative_luminance(second)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def contrast_ratio_hex(first: str, second: str) -> float:
    return contrast_ratio(hex_to_rgb(first), hex_to_rgb(second))


def wcag_levels(ratio: float, large_text: bool = False) -> Tuple[bool, bool]:
    """Return ``(passes_AA, passes_AAA)`` for a contrast ratio."""
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or ratio != ratio:
        raise ColorError(f"ratio must be a number: {ratio!r}")
    aa, aaa = (3.0, 4.5) if large_text else (4.5, 7.0)
    return (ratio >= aa, ratio >= aaa)
