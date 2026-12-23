"""Convert colors between hex strings, RGB tuples and HSL values.

* Hex strings are ``#RGB`` or ``#RRGGBB`` (case-insensitive); output is
  always lowercase ``#rrggbb``.
* RGB values are 3-tuples of integers in ``0..255``.
* HSL values are 3-tuples ``(hue, saturation, lightness)`` with hue in
  degrees ``[0, 360)`` and saturation/lightness as percentages ``0..100``.

Intermediate arithmetic uses :class:`fractions.Fraction` and
:class:`decimal.Decimal` so results are exact where possible and fully
deterministic otherwise. Invalid input raises :class:`TypeError` for wrong
types and :class:`ValueError` for out-of-range or malformed values.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Sequence, Tuple, Union

RGB = Tuple[int, int, int]
HSL = Tuple[float, float, float]
ColorLike = Union[str, Sequence[int]]

_HEX_RE = re.compile(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})")

_WCAG_THRESHOLDS = {
    ("AA", False): Decimal("4.5"),
    ("AA", True): Decimal("3"),
    ("AAA", False): Decimal("7"),
    ("AAA", True): Decimal("4.5"),
}


def parse_hex(value: str) -> RGB:
    """Parse ``#RGB`` or ``#RRGGBB`` into an RGB tuple."""
    if not isinstance(value, str):
        raise TypeError(f"hex color must be a str, got {type(value).__name__}")
    match = _HEX_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"invalid hex color {value!r}; expected #RGB or #RRGGBB")
    digits = match.group(1)
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))


def validate_rgb(rgb: Sequence[int]) -> RGB:
    """Return ``rgb`` as a tuple after checking it holds three ints in 0..255."""
    if isinstance(rgb, (str, bytes)) or not isinstance(rgb, (tuple, list)):
        raise TypeError(f"rgb must be a tuple or list, got {type(rgb).__name__}")
    if len(rgb) != 3:
        raise ValueError(f"rgb must have exactly 3 components, got {len(rgb)}")
    for component in rgb:
        if isinstance(component, bool) or not isinstance(component, int):
            raise TypeError(f"rgb components must be int, got {type(component).__name__}")
        if not 0 <= component <= 255:
            raise ValueError(f"rgb component {component} out of range 0..255")
    return (rgb[0], rgb[1], rgb[2])


def rgb_to_hex(rgb: Sequence[int]) -> str:
    """Format an RGB tuple as lowercase ``#rrggbb``."""
    r, g, b = validate_rgb(rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def normalize_hex(value: str) -> str:
    """Return the canonical lowercase ``#rrggbb`` form of a hex color."""
    return rgb_to_hex(parse_hex(value))


def _check_number(name: str, value: float) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return Fraction(value)


def rgb_to_hsl(rgb: Sequence[int]) -> HSL:
    """Convert an RGB tuple to ``(hue, saturation%, lightness%)``."""
    r, g, b = (Fraction(c, 255) for c in validate_rgb(rgb))
    high = max(r, g, b)
    low = min(r, g, b)
    lightness = (high + low) / 2
    delta = high - low
    if delta == 0:
        return (0.0, 0.0, float(lightness * 100))
    saturation = delta / (1 - abs(2 * lightness - 1))
    if high == r:
        hue = ((g - b) / delta) % 6
    elif high == g:
        hue = (b - r) / delta + 2
    else:
        hue = (r - g) / delta + 4
    return (float(hue * 60), float(saturation * 100), float(lightness * 100))


def _round_half_up(value: Fraction) -> int:
    return math.floor(value + Fraction(1, 2))


def hsl_to_rgb(hsl: Sequence[float]) -> RGB:
    """Convert ``(hue, saturation%, lightness%)`` to an RGB tuple.

    Hue may be any finite number and is wrapped into ``[0, 360)``;
    saturation and lightness must lie within ``0..100``. Channels are rounded
    half-up to the nearest integer.
    """
    if isinstance(hsl, (str, bytes)) or not isinstance(hsl, (tuple, list)):
        raise TypeError(f"hsl must be a tuple or list, got {type(hsl).__name__}")
    if len(hsl) != 3:
        raise ValueError(f"hsl must have exactly 3 components, got {len(hsl)}")
    hue = _check_number("hue", hsl[0]) % 360
    saturation = _check_number("saturation", hsl[1])
    lightness = _check_number("lightness", hsl[2])
    for name, value in (("saturation", saturation), ("lightness", lightness)):
        if not 0 <= value <= 100:
            raise ValueError(f"{name} {float(value)!r} out of range 0..100")
    sat = saturation / 100
    light = lightness / 100
    chroma = (1 - abs(2 * light - 1)) * sat
    sector = hue / 60
    x = chroma * (1 - abs(sector % 2 - 1))
    m = light - chroma / 2
    if sector < 1:
        r, g, b = chroma, x, Fraction(0)
    elif sector < 2:
        r, g, b = x, chroma, Fraction(0)
    elif sector < 3:
        r, g, b = Fraction(0), chroma, x
    elif sector < 4:
        r, g, b = Fraction(0), x, chroma
    elif sector < 5:
        r, g, b = x, Fraction(0), chroma
    else:
        r, g, b = chroma, Fraction(0), x
    return (
        _round_half_up((r + m) * 255),
        _round_half_up((g + m) * 255),
        _round_half_up((b + m) * 255),
    )


def hex_to_hsl(value: str) -> HSL:
    """Convert a hex color to ``(hue, saturation%, lightness%)``."""
    return rgb_to_hsl(parse_hex(value))


def hsl_to_hex(hsl: Sequence[float]) -> str:
    """Convert ``(hue, saturation%, lightness%)`` to lowercase ``#rrggbb``."""
    return rgb_to_hex(hsl_to_rgb(hsl))


def _to_rgb(color: ColorLike) -> RGB:
    if isinstance(color, str):
        return parse_hex(color)
    return validate_rgb(color)


def _relative_luminance(rgb: RGB) -> Decimal:
    total = Decimal(0)
    for component, weight in zip(rgb, (Decimal("0.2126"), Decimal("0.7152"), Decimal("0.0722"))):
        srgb = Decimal(component) / 255
        if srgb <= Decimal("0.04045"):
            linear = srgb / Decimal("12.92")
        else:
            linear = ((srgb + Decimal("0.055")) / Decimal("1.055")) ** Decimal("2.4")
        total += weight * linear
    return total


def relative_luminance(color: ColorLike) -> float:
    """Return the WCAG 2.x relative luminance (0..1) of a hex or RGB color."""
    rgb = _to_rgb(color)
    with localcontext() as ctx:
        ctx.prec = 40
        return float(_relative_luminance(rgb))


def _contrast_ratio(first: ColorLike, second: ColorLike) -> Decimal:
    rgb_a, rgb_b = _to_rgb(first), _to_rgb(second)
    with localcontext() as ctx:
        ctx.prec = 40
        lum_a = _relative_luminance(rgb_a)
        lum_b = _relative_luminance(rgb_b)
        lighter, darker = max(lum_a, lum_b), min(lum_a, lum_b)
        return (lighter + Decimal("0.05")) / (darker + Decimal("0.05"))


def contrast_ratio(first: ColorLike, second: ColorLike) -> float:
    """Return the WCAG contrast ratio (1..21) between two colors.

    The result is symmetric in its arguments; black on white is exactly 21.
    """
    return float(_contrast_ratio(first, second))


def meets_wcag(
    first: ColorLike, second: ColorLike, level: str = "AA", large_text: bool = False
) -> bool:
    """Return whether two colors meet the WCAG ``AA`` or ``AAA`` contrast threshold."""
    if not isinstance(level, str):
        raise TypeError(f"level must be a str, got {type(level).__name__}")
    if not isinstance(large_text, bool):
        raise TypeError(f"large_text must be a bool, got {type(large_text).__name__}")
    key = (level.upper(), large_text)
    if key not in _WCAG_THRESHOLDS:
        raise ValueError(f"unknown WCAG level {level!r}; expected 'AA' or 'AAA'")
    return _contrast_ratio(first, second) >= _WCAG_THRESHOLDS[key]
