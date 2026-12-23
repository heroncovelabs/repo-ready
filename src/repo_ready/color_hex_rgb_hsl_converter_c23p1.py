"""Convert colors between hex strings, RGB tuples and HSL, and compute WCAG contrast.

Supported representations:

* hex strings in ``#RGB`` or ``#RRGGBB`` form (case-insensitive on input,
  always lowercase ``#rrggbb`` on output);
* RGB tuples of three integers in ``0..255``;
* HSL tuples ``(hue, saturation, lightness)`` with ``hue`` in degrees (any
  finite value, normalized into ``[0, 360)``) and saturation/lightness as
  fractions in ``[0, 1]``.

RGB/HSL conversions are carried out with :class:`fractions.Fraction`, so they
involve no intermediate floating-point error and channel rounding is an exact
round-half-up.  :func:`contrast_ratio` follows the WCAG 2.x definition of
relative luminance and returns the unrounded ratio in ``[1, 21]``.  Invalid
input raises :class:`TypeError` (wrong type) or :class:`ValueError` (wrong
value).  Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Sequence, Tuple, Union

__all__ = [
    "RGB",
    "HSL",
    "ColorInput",
    "contrast_ratio",
    "hex_to_hsl",
    "hex_to_rgb",
    "hsl_to_hex",
    "hsl_to_rgb",
    "relative_luminance",
    "rgb_to_hex",
    "rgb_to_hsl",
]

RGB = Tuple[int, int, int]
HSL = Tuple[float, float, float]
ColorInput = Union[str, Sequence[int]]

_HEX_RE = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})")


def hex_to_rgb(value: str) -> RGB:
    """Parse ``#RGB`` or ``#RRGGBB`` into an RGB tuple."""
    if not isinstance(value, str):
        raise TypeError(f"hex color must be a str, got {type(value).__name__}")
    if not _HEX_RE.fullmatch(value):
        raise ValueError(f"invalid hex color {value!r}: expected #RGB or #RRGGBB")
    digits = value[1:]
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))


def rgb_to_hex(rgb: Sequence[int]) -> str:
    """Format an RGB tuple as lowercase ``#rrggbb``."""
    r, g, b = _validate_rgb(rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def rgb_to_hsl(rgb: Sequence[int]) -> HSL:
    """Convert an RGB tuple to ``(hue, saturation, lightness)``.

    Achromatic colors (grey, black, white) report hue and saturation ``0.0``.
    """
    r, g, b = (Fraction(channel, 255) for channel in _validate_rgb(rgb))
    high = max(r, g, b)
    low = min(r, g, b)
    lightness = (high + low) / 2
    delta = high - low
    if delta == 0:
        return (0.0, 0.0, float(lightness))
    saturation = delta / (1 - abs(2 * lightness - 1))
    if high == r:
        hue = 60 * (((g - b) / delta) % 6)
    elif high == g:
        hue = 60 * ((b - r) / delta + 2)
    else:
        hue = 60 * ((r - g) / delta + 4)
    return (float(hue), float(saturation), float(lightness))


def hsl_to_rgb(hue: float, saturation: float, lightness: float) -> RGB:
    """Convert HSL to an RGB tuple, rounding each channel half-up."""
    h = _to_fraction("hue", hue) % 360
    s = _to_fraction("saturation", saturation)
    lum = _to_fraction("lightness", lightness)
    for name, component in (("saturation", s), ("lightness", lum)):
        if not 0 <= component <= 1:
            raise ValueError(f"{name} must be within [0, 1], got {float(component)!r}")
    chroma = (1 - abs(2 * lum - 1)) * s
    sector = h / 60
    second = chroma * (1 - abs(sector % 2 - 1))
    offset = lum - chroma / 2
    if sector < 1:
        r, g, b = chroma, second, Fraction(0)
    elif sector < 2:
        r, g, b = second, chroma, Fraction(0)
    elif sector < 3:
        r, g, b = Fraction(0), chroma, second
    elif sector < 4:
        r, g, b = Fraction(0), second, chroma
    elif sector < 5:
        r, g, b = second, Fraction(0), chroma
    else:
        r, g, b = chroma, Fraction(0), second
    return tuple(  # type: ignore[return-value]
        math.floor((channel + offset) * 255 + Fraction(1, 2)) for channel in (r, g, b)
    )


def hex_to_hsl(value: str) -> HSL:
    """Convert ``#RGB``/``#RRGGBB`` directly to HSL."""
    return rgb_to_hsl(hex_to_rgb(value))


def hsl_to_hex(hue: float, saturation: float, lightness: float) -> str:
    """Convert HSL directly to lowercase ``#rrggbb``."""
    return rgb_to_hex(hsl_to_rgb(hue, saturation, lightness))


def relative_luminance(color: ColorInput) -> float:
    """Return the WCAG 2.x relative luminance of a hex string or RGB tuple."""
    r, g, b = (_linearize(channel) for channel in _coerce_rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(first: ColorInput, second: ColorInput) -> float:
    """Return the unrounded WCAG contrast ratio between two colors (1 to 21)."""
    lighter, darker = sorted(
        (relative_luminance(first), relative_luminance(second)), reverse=True
    )
    return (lighter + 0.05) / (darker + 0.05)


def _linearize(channel: int) -> float:
    srgb = channel / 255
    if srgb <= 0.04045:
        return srgb / 12.92
    return ((srgb + 0.055) / 1.055) ** 2.4


def _coerce_rgb(color: ColorInput) -> RGB:
    if isinstance(color, str):
        return hex_to_rgb(color)
    return _validate_rgb(color)


def _validate_rgb(rgb: Sequence[int]) -> RGB:
    if isinstance(rgb, (str, bytes)) or not isinstance(rgb, (tuple, list)):
        raise TypeError(f"RGB color must be a tuple or list, got {type(rgb).__name__}")
    if len(rgb) != 3:
        raise ValueError(f"RGB color must have exactly 3 channels, got {len(rgb)}")
    for channel in rgb:
        if isinstance(channel, bool) or not isinstance(channel, int):
            raise TypeError(f"RGB channel must be an int, got {type(channel).__name__}")
        if not 0 <= channel <= 255:
            raise ValueError(f"RGB channel must be within 0..255, got {channel}")
    return (rgb[0], rgb[1], rgb[2])


def _to_fraction(name: str, value: float) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return Fraction(value)
