"""Convert colors between hex strings, RGB tuples and HSL, and compute WCAG contrast.

* Hex strings are ``#RGB`` or ``#RRGGBB`` (case-insensitive, leading ``#``
  required) and are always emitted as lowercase ``#rrggbb``.
* RGB values are ``(r, g, b)`` tuples of integers in ``0..255``.
* HSL values are ``(h, s, l)`` tuples of floats: hue in degrees ``[0, 360)``
  and saturation/lightness as percentages ``[0, 100]``.

``relative_luminance`` and ``contrast_ratio`` follow the WCAG 2.x definitions
exactly (sRGB linearisation threshold ``0.04045``, ratio
``(L1 + 0.05) / (L2 + 0.05)``) without rounding.  Invalid input raises
``TypeError`` for wrong types and ``ValueError`` for bad values.
"""

from __future__ import annotations

import math
import re
from typing import Union

RGB = tuple[int, int, int]
HSL = tuple[float, float, float]
Color = Union[str, RGB]

_HEX_RE = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})")


def hex_to_rgb(text: str) -> RGB:
    """Parse ``#RGB`` or ``#RRGGBB`` into an ``(r, g, b)`` tuple."""
    if not isinstance(text, str):
        raise TypeError(f"hex color must be a str, got {type(text).__name__}")
    if not _HEX_RE.fullmatch(text):
        raise ValueError(f"invalid hex color {text!r}; expected #RGB or #RRGGBB")
    digits = text[1:]
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))


def rgb_to_hex(rgb: RGB) -> str:
    """Format an ``(r, g, b)`` tuple as lowercase ``#rrggbb``."""
    r, g, b = _validate_rgb(rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def rgb_to_hsl(rgb: RGB) -> HSL:
    """Convert an ``(r, g, b)`` tuple to ``(h, s, l)``; achromatic hue is ``0.0``."""
    # Work on the integer channels so ratios such as full saturation are exact.
    r, g, b = _validate_rgb(rgb)
    high = max(r, g, b)
    low = min(r, g, b)
    lightness = (high + low) * 100 / 510
    delta = high - low
    if delta == 0:
        return (0.0, 0.0, lightness)
    saturation = delta * 100 / (255 - abs(high + low - 255))
    if high == r:
        hue = ((g - b) / delta) % 6
    elif high == g:
        hue = (b - r) / delta + 2
    else:
        hue = (r - g) / delta + 4
    return ((hue * 60) % 360, saturation, lightness)


def hsl_to_rgb(hsl: HSL) -> RGB:
    """Convert ``(h, s, l)`` to an ``(r, g, b)`` tuple, rounding half up.

    Hue may be any finite number and is wrapped modulo 360; saturation and
    lightness must lie in ``[0, 100]``.
    """
    hue, saturation, lightness = _validate_hsl(hsl)
    s = saturation / 100
    l = lightness / 100
    chroma = (1 - abs(2 * l - 1)) * s
    sector = hue / 60
    second = chroma * (1 - abs(sector % 2 - 1))
    match int(sector):
        case 0:
            r, g, b = chroma, second, 0.0
        case 1:
            r, g, b = second, chroma, 0.0
        case 2:
            r, g, b = 0.0, chroma, second
        case 3:
            r, g, b = 0.0, second, chroma
        case 4:
            r, g, b = second, 0.0, chroma
        case _:
            r, g, b = chroma, 0.0, second
    offset = l - chroma / 2
    return (_to_byte(r + offset), _to_byte(g + offset), _to_byte(b + offset))


def hex_to_hsl(text: str) -> HSL:
    """Convert a hex string directly to ``(h, s, l)``."""
    return rgb_to_hsl(hex_to_rgb(text))


def hsl_to_hex(hsl: HSL) -> str:
    """Convert ``(h, s, l)`` directly to lowercase ``#rrggbb``."""
    return rgb_to_hex(hsl_to_rgb(hsl))


def relative_luminance(color: Color) -> float:
    """Return the WCAG relative luminance (``0.0``..``1.0``) of a hex string or RGB tuple."""
    r, g, b = (_linearize(channel) for channel in _to_rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(first: Color, second: Color) -> float:
    """Return the WCAG contrast ratio (``1.0``..``21.0``) between two colors; order-independent."""
    lighter, darker = sorted(
        (relative_luminance(first), relative_luminance(second)), reverse=True
    )
    return (lighter + 0.05) / (darker + 0.05)


def _to_rgb(color: Color) -> RGB:
    if isinstance(color, str):
        return hex_to_rgb(color)
    return _validate_rgb(color)


def _linearize(channel: int) -> float:
    srgb = channel / 255
    if srgb <= 0.04045:
        return srgb / 12.92
    return ((srgb + 0.055) / 1.055) ** 2.4


def _to_byte(fraction: float) -> int:
    return min(255, max(0, math.floor(fraction * 255 + 0.5)))


def _validate_rgb(rgb: object) -> RGB:
    if not isinstance(rgb, tuple):
        raise TypeError(f"RGB color must be a tuple, got {type(rgb).__name__}")
    if len(rgb) != 3:
        raise ValueError(f"RGB color must have 3 channels, got {len(rgb)}")
    for channel in rgb:
        if isinstance(channel, bool) or not isinstance(channel, int):
            raise TypeError(f"RGB channel must be an int, got {type(channel).__name__}")
        if not 0 <= channel <= 255:
            raise ValueError(f"RGB channel {channel} out of range 0..255")
    return (rgb[0], rgb[1], rgb[2])


def _validate_hsl(hsl: object) -> HSL:
    if not isinstance(hsl, tuple):
        raise TypeError(f"HSL color must be a tuple, got {type(hsl).__name__}")
    if len(hsl) != 3:
        raise ValueError(f"HSL color must have 3 components, got {len(hsl)}")
    for component in hsl:
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise TypeError(
                f"HSL component must be a number, got {type(component).__name__}"
            )
        if not math.isfinite(component):
            raise ValueError(f"HSL component must be finite, got {component}")
    hue, saturation, lightness = (float(component) for component in hsl)
    for name, value in (("saturation", saturation), ("lightness", lightness)):
        if not 0 <= value <= 100:
            raise ValueError(f"HSL {name} {value} out of range 0..100")
    return (hue % 360, saturation, lightness)
