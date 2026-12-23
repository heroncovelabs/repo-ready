"""Parse ISO-8601 duration strings of the form ``PnDTnHnMnS`` into integer seconds.

Only the day, hour, minute and second designators are supported.  A day is
exactly 86400 seconds, so the result is calendar-independent and exact.

Rejected inputs (all raise :class:`ValueError`):

* empty strings, and strings with no component (``"P"``);
* any sign, so negative (``"-PT1S"``) and explicitly positive durations
  (``"+PT1S"``) are refused;
* fractional components (``"PT1.5S"``, ``"PT1,5S"``);
* years, months and weeks, whose length in seconds is ambiguous (``"P1Y"``,
  ``"P1M"``, ``"P1W"``);
* a time component written without ``T`` (``"P1H"``), an empty time part
  (``"P1DT"``), components out of order or repeated (``"PT1M1H"``,
  ``"PT1H1H"``), and any other malformed text.

Input must be upper case and carry no surrounding whitespace.
"""

from __future__ import annotations

import re

SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 86400

_DURATION_RE = re.compile(
    r"P"
    r"(?:(?P<days>[0-9]+)D)?"
    r"(?:T(?=[0-9])"
    r"(?:(?P<hours>[0-9]+)H)?"
    r"(?:(?P<minutes>[0-9]+)M)?"
    r"(?:(?P<seconds>[0-9]+)S)?"
    r")?"
    r"\Z"
)
_SIGN_RE = re.compile(r"[+-]")
_FRACTION_RE = re.compile(r"[.,]")
_CALENDAR_RE = re.compile(r"P[^T]*?[YMW]")


def parse_iso8601_duration(text: str) -> int:
    """Return the length in whole seconds of an ISO-8601 duration.

    ``text`` must match ``P[nD][T[nH][nM][nS]]`` where each ``n`` is a string
    of ASCII digits.  At least one component must be present, and a ``T``
    must be followed by at least one time component.  Days count as 86400
    seconds, hours as 3600 and minutes as 60.

    Examples:
        ``"P1DT2H3M4S"`` -> ``93784``; ``"PT90M"`` -> ``5400``;
        ``"P0D"`` -> ``0``.

    Raises:
        TypeError: if ``text`` is not a string.
        ValueError: if ``text`` is empty, signed, fractional, uses years,
            months or weeks, or is otherwise not a valid ``PnDTnHnMnS``
            duration.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not text:
        raise ValueError("duration must not be empty")
    if _SIGN_RE.search(text):
        raise ValueError(f"signed durations are not supported: {text!r}")
    if _FRACTION_RE.search(text):
        raise ValueError(f"fractional components are not supported: {text!r}")

    match = _DURATION_RE.match(text)
    if match is None:
        if _CALENDAR_RE.match(text):
            raise ValueError(
                f"years, months and weeks are ambiguous and not supported: {text!r}"
            )
        raise ValueError(f"invalid ISO-8601 duration: {text!r}")

    parts = match.groupdict()
    if all(value is None for value in parts.values()):
        raise ValueError(f"duration has no components: {text!r}")

    days = int(parts["days"] or 0)
    hours = int(parts["hours"] or 0)
    minutes = int(parts["minutes"] or 0)
    seconds = int(parts["seconds"] or 0)
    return (
        days * SECONDS_PER_DAY
        + hours * SECONDS_PER_HOUR
        + minutes * SECONDS_PER_MINUTE
        + seconds
    )
