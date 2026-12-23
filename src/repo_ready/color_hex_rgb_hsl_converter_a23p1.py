"""Convert between hex strings, 0..255 RGB tuples and HSL, and compute WCAG contrast.

Pure standard library.  Colours are accepted either as a hex string
(``#RGB`` or ``#RRGGBB``, case-insensitive) or as a sequence of three ints in
0..255.  Results:

- :func:`parse_hex` returns an ``(r, g, b)`` tuple of ints;
- :func:`format_hex` returns a lowercase ``#rrggbb`` string;
- :func:`rgb_to_hsl` returns ``(h, s, l)`` with hue ``h`` in degrees ``[0, 360)``
  and saturation ``s`` and lightness ``l`` as percentages ``[0, 100]``;
- :func:`hsl_to_rgb` returns the nearest ``(r, g, b)`` ints in 0..255;
- :func:`contrast_ratio` returns the WCAG 2.x contrast ratio in ``[1, 21]``.

Malformed content raises :class:`ValueError`; a value of the wrong Python type
raises :class:`TypeError`.
"""

from __future__ import annotations

import math
import string
from collections.abc import Sequence

__all__ = [
    "contrast_ratio",
    "format_hex",
    "hsl_to_rgb",
    "parse_hex",
    "relative_luminance",
    "rgb_to_hsl",
    "to_rgb",
    "validate_rgb",
]

RGB = tuple[int, int, int]
HSL = tuple[float, float, float]

_MAX_CHANNEL = 255


def parse_hex(value: str) -> RGB:
    """Parse ``#RGB`` or ``#RRGGBB`` into an ``(r, g, b)`` tuple.

    Raises :class:`ValueError` for any other length, a missing leading ``#``,
    or non-hexadecimal digits (whitespace is not stripped).
    """
    if not isinstance(value, str):
        raise TypeError(f"hex colour must be a str, got {type(value).__name__}")
    if len(value) not in (4, 7) or value[0] != "#":
        raise ValueError(f"hex colour must be #RGB or #RRGGBB, got {value!r}")
    digits = value[1:]
    if any(ch not in string.hexdigits for ch in digits):
        raise ValueError(f"hex colour contains non-hex digits: {value!r}")
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))


def validate_rgb(value: object) -> RGB:
    """Return ``value`` as an ``(r, g, b)`` tuple after validating it.

    Each channel must be an ``int`` (bools are rejected) in 0..255, and the
    sequence must have exactly three channels.
    """
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError(f"RGB value must be a sequence of 3 ints, got {type(value).__name__}")
    if len(value) != 3:
        raise ValueError(f"RGB value must have 3 channels, got {len(value)}")
    for channel in value:
        if isinstance(channel, bool) or not isinstance(channel, int):
            raise ValueError(f"RGB channel must be an int, got {channel!r}")
        if not 0 <= channel <= _MAX_CHANNEL:
            raise ValueError(f"RGB channel must be in 0..255, got {channel}")
    return (value[0], value[1], value[2])


def to_rgb(value: object) -> RGB:
    """Accept a hex string or an RGB sequence and return an ``(r, g, b)`` tuple."""
    if isinstance(value, str):
        return parse_hex(value)
    return validate_rgb(value)


def format_hex(value: object) -> str:
    """Return the lowercase ``#rrggbb`` form of a hex string or RGB sequence."""
    r, g, b = to_rgb(value)
    return f"#{r:02x}{g:02x}{b:02x}"


def _check_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def rgb_to_hsl(value: object) -> HSL:
    """Convert a hex string or RGB sequence to ``(h, s, l)``.

    ``h`` is in degrees ``[0, 360)``; ``s`` and ``l`` are percentages in
    ``[0, 100]``.  Greys have hue and saturation ``0``.
    """
    r, g, b = (channel / _MAX_CHANNEL for channel in to_rgb(value))
    high = max(r, g, b)
    low = min(r, g, b)
    lightness = (high + low) / 2
    delta = high - low
    if delta == 0:
        return (0.0, 0.0, lightness * 100)
    saturation = delta / (1 - abs(2 * lightness - 1))
    if high == r:
        hue = (g - b) / delta + (6 if g < b else 0)
    elif high == g:
        hue = (b - r) / delta + 2
    else:
        hue = (r - g) / delta + 4
    return (hue * 60, saturation * 100, lightness * 100)


def hsl_to_rgb(h: object, s: object, l: object) -> RGB:
    """Convert ``h`` degrees, ``s`` and ``l`` percentages to nearest ``(r, g, b)``.

    ``h`` must satisfy ``0 <= h < 360``; ``s`` and ``l`` must satisfy
    ``0 <= value <= 100``.  Non-numeric, boolean, or non-finite inputs raise
    :class:`ValueError`.
    """
    hue = _check_number(h, "hue")
    sat = _check_number(s, "saturation")
    light = _check_number(l, "lightness")
    if not 0 <= hue < 360:
        raise ValueError(f"hue must be in [0, 360), got {h!r}")
    if not 0 <= sat <= 100:
        raise ValueError(f"saturation must be in [0, 100], got {s!r}")
    if not 0 <= light <= 100:
        raise ValueError(f"lightness must be in [0, 100], got {l!r}")

    sat /= 100
    light /= 100
    chroma = (1 - abs(2 * light - 1)) * sat
    sector = hue / 60
    x = chroma * (1 - abs(sector % 2 - 1))
    offset = light - chroma / 2
    if sector < 1:
        parts = (chroma, x, 0.0)
    elif sector < 2:
        parts = (x, chroma, 0.0)
    elif sector < 3:
        parts = (0.0, chroma, x)
    elif sector < 4:
        parts = (0.0, x, chroma)
    elif sector < 5:
        parts = (x, 0.0, chroma)
    else:
        parts = (chroma, 0.0, x)

    channels = []
    for part in parts:
        scaled = math.floor((part + offset) * _MAX_CHANNEL + 0.5)
        channels.append(min(_MAX_CHANNEL, max(0, scaled)))
    return (channels[0], channels[1], channels[2])


def _linearise(channel: int) -> float:
    srgb = channel / _MAX_CHANNEL
    if srgb <= 0.03928:
        return srgb / 12.92
    return ((srgb + 0.055) / 1.055) ** 2.4


def relative_luminance(value: object) -> float:
    """Return the WCAG 2.x relative luminance of a colour, in ``[0, 1]``."""
    r, g, b = (_linearise(channel) for channel in to_rgb(value))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(first: object, second: object) -> float:
    """Return the WCAG 2.x contrast ratio between two colours, in ``[1, 21]``.

    The ratio is ``(L1 + 0.05) / (L2 + 0.05)`` where ``L1`` is the lighter of
    the two relative luminances.  It is symmetric in its arguments.
    """
    lum_a = relative_luminance(first)
    lum_b = relative_luminance(second)
    lighter = max(lum_a, lum_b)
    darker = min(lum_a, lum_b)
    return (lighter + 0.05) / (darker + 0.05)
