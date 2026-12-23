"""Parse ISO-8601 durations of the form ``PnDTnHnMnS`` into integer seconds.

Only the unambiguous, fixed-length subset of ISO-8601 durations is accepted:
days (``D``) in the date part and hours (``H``), minutes (``M``) and seconds
(``S``) in the time part.  A day is counted as exactly 86 400 seconds.

The following inputs are rejected with :class:`DurationParseError`:

* signs (``-P1D``, ``P-1D``, ``+P1D``) -- negative durations are not allowed;
* calendar units whose length varies (years ``Y``, months ``M`` in the date
  part, weeks ``W``);
* fractional components (``PT1.5S``, ``PT1,5S``), which cannot map to an
  exact integer number of seconds;
* empty designators (``P``, ``PT``, ``P1DT``), repeated or out-of-order
  components, lowercase designators, whitespace and non-ASCII digits.
"""

from __future__ import annotations

import re

SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 60 * SECONDS_PER_MINUTE
SECONDS_PER_DAY = 24 * SECONDS_PER_HOUR

_DURATION_RE = re.compile(
    r"P"
    r"(?:(?P<days>[0-9]+)D)?"
    r"(?:T"
    r"(?:(?P<hours>[0-9]+)H)?"
    r"(?:(?P<minutes>[0-9]+)M)?"
    r"(?:(?P<seconds>[0-9]+)S)?"
    r")?"
)
_UNIT_SECONDS = (
    ("days", SECONDS_PER_DAY),
    ("hours", SECONDS_PER_HOUR),
    ("minutes", SECONDS_PER_MINUTE),
    ("seconds", 1),
)


class DurationParseError(ValueError):
    """Raised when a string is not a supported ISO-8601 duration."""


def _explain_rejection(text: str) -> str:
    """Return a human-readable reason why ``text`` failed to match."""
    if not text:
        return "duration is empty"
    if "-" in text or "+" in text:
        return "signed or negative components are not allowed"
    if "." in text or "," in text:
        return "fractional components are not allowed"
    if not text.startswith("P"):
        return "duration must start with 'P'"
    date_part = text[1:].split("T", 1)[0]
    if any(unit in date_part for unit in "YMW"):
        return "years, months and weeks are ambiguous and not allowed"
    return "expected the form PnDTnHnMnS"


def parse_duration(text: str) -> int:
    """Parse an ISO-8601 ``PnDTnHnMnS`` duration into exact integer seconds.

    >>> parse_duration("P1DT2H3M4S")
    93784
    >>> parse_duration("PT0S")
    0

    Raises :class:`TypeError` if ``text`` is not a ``str`` and
    :class:`DurationParseError` if it is not a valid, unambiguous,
    non-negative duration.
    """
    if not isinstance(text, str):
        raise TypeError(f"duration must be a str, not {type(text).__name__}")

    match = _DURATION_RE.fullmatch(text)
    if match is None:
        raise DurationParseError(
            f"invalid ISO-8601 duration {text!r}: {_explain_rejection(text)}"
        )
    if text.endswith("T"):
        raise DurationParseError(
            f"invalid ISO-8601 duration {text!r}: 'T' must be followed by "
            "at least one time component"
        )
    if all(value is None for value in match.groupdict().values()):
        raise DurationParseError(
            f"invalid ISO-8601 duration {text!r}: no components given"
        )

    total = 0
    for name, multiplier in _UNIT_SECONDS:
        value = match.group(name)
        if value is not None:
            total += int(value) * multiplier
    return total
