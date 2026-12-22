"""Parse ISO-8601 durations of the form ``PnDTnHnMnS`` into exact seconds.

Pure standard library.  Only components with a fixed length in seconds are
accepted, so the result is always an exact, deterministic integer:

* ``nD`` -- days (86400 seconds each), before the ``T`` designator;
* ``nH``, ``nM``, ``nS`` -- hours, minutes and seconds, after ``T``.

Everything else is rejected with :class:`Iso8601DurationError`:

* a leading sign (``-P1D``, ``+PT1S``) or a negative component;
* calendar-dependent components (years ``Y``, months ``M`` before ``T`` and
  weeks ``W``), whose length in seconds is ambiguous;
* fractional values (``PT1.5S``, ``PT0,5H``), which are not exact seconds;
* empty durations (``P``, ``PT``, ``P1DT``), repeated or out-of-order
  components, lowercase designators, whitespace and non-ASCII digits.
"""

from __future__ import annotations

import re

__all__ = ["Iso8601DurationError", "parse_iso8601_duration"]

SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 60 * SECONDS_PER_MINUTE
SECONDS_PER_DAY = 24 * SECONDS_PER_HOUR

_DURATION_RE = re.compile(
    r"P"
    r"(?:(?P<days>[0-9]+)D)?"
    r"(?P<time>T"
    r"(?:(?P<hours>[0-9]+)H)?"
    r"(?:(?P<minutes>[0-9]+)M)?"
    r"(?:(?P<seconds>[0-9]+)S)?"
    r")?"
)


class Iso8601DurationError(ValueError):
    """Raised when a string is not a supported ISO-8601 duration."""


def parse_iso8601_duration(text: str) -> int:
    """Return the number of seconds described by the duration ``text``.

    ``text`` must match ``PnDTnHnMnS`` exactly, with every component optional
    but at least one present, and at least one time component after ``T``.

    Raises :class:`TypeError` when ``text`` is not a string and
    :class:`Iso8601DurationError` for any malformed, negative or ambiguous
    duration.
    """
    if not isinstance(text, str):
        raise TypeError(f"duration must be a str, not {type(text).__name__}")
    _reject_unsupported(text)

    match = _DURATION_RE.fullmatch(text)
    if match is None:
        raise Iso8601DurationError(f"invalid ISO-8601 duration: {text!r}")

    days, hours, minutes, seconds = match.group("days", "hours", "minutes", "seconds")
    if match.group("time") is not None and hours is None and minutes is None and seconds is None:
        raise Iso8601DurationError(f"time designator 'T' has no components: {text!r}")
    if days is None and match.group("time") is None:
        raise Iso8601DurationError(f"duration has no components: {text!r}")

    return (
        int(days or 0) * SECONDS_PER_DAY
        + int(hours or 0) * SECONDS_PER_HOUR
        + int(minutes or 0) * SECONDS_PER_MINUTE
        + int(seconds or 0)
    )


def _reject_unsupported(text: str) -> None:
    """Raise a specific error for well-known but unsupported duration forms."""
    if "-" in text or "+" in text:
        raise Iso8601DurationError(f"negative or signed durations are not supported: {text!r}")
    if "." in text or "," in text:
        raise Iso8601DurationError(f"fractional components are not supported: {text!r}")
    date_part = text.partition("T")[0]
    for designator, name in (("Y", "years"), ("M", "months"), ("W", "weeks")):
        if designator in date_part:
            raise Iso8601DurationError(
                f"ambiguous calendar component ({name}) is not supported: {text!r}"
            )
