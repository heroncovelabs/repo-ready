"""Validate user crontab entries (macros and 5-field schedules)."""

from __future__ import annotations

from dataclasses import dataclass

MACROS: tuple[str, ...] = (
    "@reboot",
    "@yearly",
    "@annually",
    "@monthly",
    "@weekly",
    "@daily",
    "@midnight",
    "@hourly",
)

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_DAYS = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")

# name, min, max, names (value of first name)
_FIELDS: tuple[tuple[str, int, int, tuple[str, ...], int], ...] = (
    ("minute", 0, 59, (), 0),
    ("hour", 0, 23, (), 0),
    ("day_of_month", 1, 31, (), 1),
    ("month", 1, 12, _MONTHS, 1),
    ("day_of_week", 0, 7, _DAYS, 0),
)


class CrontabError(ValueError):
    """Raised when a crontab line is invalid."""


@dataclass(frozen=True)
class CrontabEntry:
    """A validated crontab entry. ``schedule`` is a macro or the 5 fields."""

    schedule: str
    command: str
    macro: str | None = None


def _value(token: str, name: str, lo: int, hi: int, names: tuple[str, ...], base: int) -> int:
    if token.isascii() and token.isdigit():
        num = int(token)
    elif names and token.lower() in names:
        num = names.index(token.lower()) + base
    else:
        raise CrontabError(f"invalid value {token!r} in {name} field")
    if num < lo or num > hi:
        raise CrontabError(f"{name} value {num} out of range {lo}-{hi}")
    return num


def _validate_field(text: str, spec: tuple[str, int, int, tuple[str, ...], int]) -> None:
    name, lo, hi, names, base = spec
    if not text:
        raise CrontabError(f"empty {name} field")
    for item in text.split(","):
        if not item:
            raise CrontabError(f"empty item in {name} field")
        rng, sep, step = item.partition("/")
        if sep:
            if not (step.isascii() and step.isdigit()) or int(step) < 1:
                raise CrontabError(f"invalid step {step!r} in {name} field")
        if rng == "*":
            continue
        start, dash, end = rng.partition("-")
        a = _value(start, name, lo, hi, names, base)
        if dash:
            b = _value(end, name, lo, hi, names, base)
            if a > b:
                raise CrontabError(f"descending range {rng!r} in {name} field")


def validate_crontab_line(line: str) -> CrontabEntry:
    """Validate one crontab line and return the parsed entry.

    Raises ``CrontabError`` for anything not positively recognised.
    """
    if not isinstance(line, str):
        raise CrontabError("crontab line must be a string")
    if "\n" in line or "\r" in line:
        raise CrontabError("crontab line must be a single line")
    stripped = line.strip()
    if not stripped:
        raise CrontabError("empty crontab line")
    if stripped.startswith("#"):
        raise CrontabError("comment lines are not entries")
    if stripped.startswith("@"):
        parts = stripped.split(None, 1)
        macro = parts[0].lower()
        if macro not in MACROS:
            raise CrontabError(f"unknown macro {parts[0]!r}")
        if len(parts) < 2:
            raise CrontabError("missing command")
        return CrontabEntry(schedule=macro, command=parts[1].strip(), macro=macro)
    parts = stripped.split(None, 5)
    if len(parts) < 6:
        raise CrontabError("expected 5 schedule fields followed by a command")
    for text, spec in zip(parts[:5], _FIELDS):
        _validate_field(text, spec)
    return CrontabEntry(schedule=" ".join(parts[:5]), command=parts[5].strip())


def is_valid_crontab_line(line: str) -> bool:
    """Return True if ``line`` is a valid crontab entry."""
    try:
        validate_crontab_line(line)
    except CrontabError:
        return False
    return True
