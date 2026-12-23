"""Convert between hex, RGB and HSL colors and compute WCAG contrast ratios.

Representations:

* hex: ``#RGB`` or ``#RRGGBB``, either letter case on input; output is always
  lowercase ``#rrggbb``.
* RGB: ``(red, green, blue)`` integers from 0 to 255.
* HSL: ``(hue, saturation, lightness)`` with the hue in degrees and the other
  two in percent (0 to 100), as in CSS.  Results are unrounded floats with the
  hue in ``[0, 360)``; grays have hue and saturation 0.  On input any finite
  hue is accepted and wraps around the color wheel.

The HSL conversions use rational arithmetic, so a channel falling exactly
halfway between two integers always rounds up, and converting RGB to HSL and
back returns the original color.

Contrast follows the WCAG 2.x definitions of relative luminance and contrast
ratio.  Ratios are not rounded, so compare them directly with thresholds such
as 4.5: a ratio of 4.499 does not pass.  Invalid input raises ``ValueError``.
Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from numbers import Rational, Real

__all__ = [
    "contrast_ratio",
    "hex_to_hsl",
    "hex_to_rgb",
    "hsl_to_hex",
    "hsl_to_rgb",
    "relative_luminance",
    "rgb_to_hex",
    "rgb_to_hsl",
]

RGB = tuple[int, int, int]
HSL = tuple[float, float, float]

_HEX_RE = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})")


def hex_to_rgb(value: str) -> RGB:
    """Parse ``#RGB`` or ``#RRGGBB`` into an RGB tuple."""
    if not isinstance(value, str) or not _HEX_RE.fullmatch(value):
        raise ValueError("hex color must be a '#RGB' or '#RRGGBB' string")
    digits = value[1:]
    if len(digits) == 3:
        digits = "".join(char * 2 for char in digits)
    return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))


def rgb_to_hex(rgb: RGB) -> str:
    """Format an RGB tuple as lowercase ``#rrggbb``."""
    red, green, blue = _validate_rgb(rgb)
    return f"#{red:02x}{green:02x}{blue:02x}"


def rgb_to_hsl(rgb: RGB) -> HSL:
    """Convert an RGB tuple to ``(hue, saturation, lightness)``."""
    red, green, blue = (Fraction(channel, 255) for channel in _validate_rgb(rgb))
    high = max(red, green, blue)
    low = min(red, green, blue)
    chroma = high - low
    lightness = (high + low) / 2
    if not chroma:
        return (0.0, 0.0, float(lightness * 100))
    saturation = chroma / (1 - abs(2 * lightness - 1))
    if high == red:
        sector = (green - blue) / chroma % 6
    elif high == green:
        sector = (blue - red) / chroma + 2
    else:
        sector = (red - green) / chroma + 4
    return (float(sector * 60), float(saturation * 100), float(lightness * 100))


def hsl_to_rgb(hsl: HSL) -> RGB:
    """Convert ``(hue, saturation, lightness)`` to the nearest RGB tuple."""
    if not isinstance(hsl, (tuple, list)) or len(hsl) != 3:
        raise ValueError("HSL color must be a (hue, saturation, lightness) tuple")
    hue, saturation, lightness = (_to_fraction(component) for component in hsl)
    if not (0 <= saturation <= 100 and 0 <= lightness <= 100):
        raise ValueError("saturation and lightness must be between 0 and 100")
    saturation /= 100
    lightness /= 100
    amplitude = saturation * min(lightness, 1 - lightness)

    def channel(offset: int) -> int:
        position = (offset + hue / 30) % 12
        level = lightness - amplitude * max(-1, min(position - 3, 9 - position, 1))
        return math.floor(level * 255 + Fraction(1, 2))

    return (channel(0), channel(8), channel(4))


def hex_to_hsl(value: str) -> HSL:
    """Convert a hex color to ``(hue, saturation, lightness)``."""
    return rgb_to_hsl(hex_to_rgb(value))


def hsl_to_hex(hsl: HSL) -> str:
    """Convert ``(hue, saturation, lightness)`` to lowercase ``#rrggbb``."""
    return rgb_to_hex(hsl_to_rgb(hsl))


def relative_luminance(color: str | RGB) -> float:
    """Return the WCAG relative luminance, from 0.0 (black) to 1.0 (white).

    ``color`` is a hex string or an RGB tuple.
    """
    rgb = hex_to_rgb(color) if isinstance(color, str) else _validate_rgb(color)
    red, green, blue = (_linearize(channel) for channel in rgb)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast_ratio(first: str | RGB, second: str | RGB) -> float:
    """Return the WCAG contrast ratio of two colors, from 1.0 to 21.0.

    Each color is a hex string or an RGB tuple; their order does not matter.
    """
    darker, lighter = sorted((relative_luminance(first), relative_luminance(second)))
    return (lighter + 0.05) / (darker + 0.05)


def _linearize(channel: int) -> float:
    value = channel / 255
    if value <= 0.04045:
        return value / 12.92
    return ((value + 0.055) / 1.055) ** 2.4


def _validate_rgb(rgb: RGB) -> RGB:
    if not isinstance(rgb, (tuple, list)) or len(rgb) != 3:
        raise ValueError("RGB color must be a (red, green, blue) tuple")
    for channel in rgb:
        if isinstance(channel, bool) or not isinstance(channel, int):
            raise ValueError("RGB channels must be integers")
        if not 0 <= channel <= 255:
            raise ValueError("RGB channels must be between 0 and 255")
    return (rgb[0], rgb[1], rgb[2])


def _to_fraction(component: float) -> Fraction:
    if isinstance(component, bool) or not isinstance(component, Real):
        raise ValueError("HSL components must be real numbers")
    if isinstance(component, Rational):
        return Fraction(component)
    if not math.isfinite(component):
        raise ValueError("HSL components must be finite")
    return Fraction(float(component))
