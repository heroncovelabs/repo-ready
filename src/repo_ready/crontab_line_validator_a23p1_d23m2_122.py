"""Validate user crontab entries (macros and 5-field schedules)."""

from __future__ import annotations

from dataclasses import dataclass

MACROS: tuple[str, ...] = (
    "@annually",
    "@daily",
    "@hourly",
    "@midnight",
    "@monthly",
    "@reboot",
    "@weekly",
    "@yearly",
)

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_DAYS = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")

# name, min, max, names (value offset)
_FIELDS: tuple[tuple[str, int, int, tuple[str, ...], int], ...] = (
    ("minute", 0, 59, (), 0),
    ("hour", 0, 23, (), 0),
    ("day_of_month", 1, 31, (), 0),
    ("month", 1, 12, _MONTHS, 1),
    ("day_of_week", 0, 7, _DAYS, 0),
)


class CrontabValidationError(ValueError):
    """Raised when a crontab line is invalid."""


@dataclass(frozen=True)
class CrontabEntry:
    """A validated crontab entry."""

    schedule: str
    fields: tuple[str, ...]
    command: str
    is_macro: bool


def _value(token: str, name: str, lo: int, hi: int, names: tuple[str, ...], offset: int) -> int:
    if token.isascii() and token.isdigit():
        number = int(token)
    elif names and token.lower() in names:
        number = names.index(token.lower()) + offset
    else:
        raise CrontabValidationError(f"{name}: invalid value {token!r}")
    if number < lo or number > hi:
        raise CrontabValidationError(f"{name}: value {number} out of range {lo}-{hi}")
    return number


def _validate_field(text: str, spec: tuple[str, int, int, tuple[str, ...], int]) -> None:
    name, lo, hi, names, offset = spec
    if not text:
        raise CrontabValidationError(f"{name}: empty field")
    for item in text.split(","):
        if not item:
            raise CrontabValidationError(f"{name}: empty list item in {text!r}")
        base, sep, step = item.partition("/")
        if sep:
            if not (step.isascii() and step.isdigit()) or int(step) < 1:
                raise CrontabValidationError(f"{name}: invalid step {step!r}")
            if int(step) > hi:
                raise CrontabValidationError(f"{name}: step {step} out of range 1-{hi}")
        if base == "*":
            continue
        if "-" in base:
            parts = base.split("-")
            if len(parts) != 2:
                raise CrontabValidationError(f"{name}: invalid range {base!r}")
            start = _value(parts[0], name, lo, hi, names, offset)
            end = _value(parts[1], name, lo, hi, names, offset)
            if start > end:
                raise CrontabValidationError(f"{name}: reversed range {base!r}")
        else:
            _value(base, name, lo, hi, names, offset)


def parse_crontab_line(line: str) -> CrontabEntry:
    """Validate one crontab line and return its parts.

    Raises CrontabValidationError (or TypeError for non-str input).
    """
    if not isinstance(line, str):
        raise TypeError("line must be a str")
    parts = line.strip().split(None, 1)
    if not parts:
        raise CrontabValidationError("empty line")
    if "\n" in line.strip() or "\r" in line.strip():
        raise CrontabValidationError("line must be a single line")
    first = parts[0]
    if first.startswith("@"):
        if first not in MACROS:
            raise CrontabValidationError(f"unknown macro {first!r}")
        command = parts[1].strip() if len(parts) > 1 else ""
        if not command:
            raise CrontabValidationError("missing command")
        return CrontabEntry(first, (), command, True)
    tokens = line.strip().split(None, 5)
    if len(tokens) < 6:
        if len(tokens) == 5:
            raise CrontabValidationError("missing command")
        raise CrontabValidationError(f"expected 5 schedule fields, got {len(tokens)}")
    for text, spec in zip(tokens[:5], _FIELDS):
        _validate_field(text, spec)
    command = tokens[5].strip()
    if not command:
        raise CrontabValidationError("missing command")
    return CrontabEntry(" ".join(tokens[:5]), tuple(tokens[:5]), command, False)


def is_valid_crontab_line(line: str) -> bool:
    """Return True if the line is a valid crontab entry."""
    try:
        parse_crontab_line(line)
    except CrontabValidationError:
        return False
    return True
