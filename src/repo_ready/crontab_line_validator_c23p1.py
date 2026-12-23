"""Validate user crontab lines.

Pure standard library.  :func:`parse_crontab_line` parses one line of a user
crontab (no user column) and returns a :class:`CrontabEntry`, or ``None`` for a
blank or ``#`` comment line.  Invalid lines raise :class:`CrontabLineError`;
a non-string argument raises :class:`TypeError`.  :func:`is_valid_crontab_line`
is the boolean form.

A schedule is either a macro from :data:`MACROS` (``@daily``, ``@hourly``, ...)
or five whitespace-separated fields followed by a command:

=============  ========  ===============================
field          range     names
=============  ========  ===============================
minute         0-59
hour           0-23
day of month   1-31
month          1-12      ``jan``-``dec``
day of week    0-7       ``sun``-``sat`` (``7`` is Sunday)
=============  ========  ===============================

Each field is a comma-separated list of ``*``, ``N``, ``A-B``, ``*/S`` or
``A-B/S`` items.  Names are case-insensitive and may be used for single values
and range bounds.  Values are expanded into sorted, de-duplicated tuples, with
day-of-week ``7`` folded into ``0``, so equal schedules compare equal.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "FIELD_NAMES",
    "MACROS",
    "CrontabEntry",
    "CrontabLineError",
    "is_valid_crontab_line",
    "parse_crontab_line",
]

#: Schedule field names, in crontab column order.
FIELD_NAMES: tuple[str, ...] = ("minute", "hour", "day_of_month", "month", "day_of_week")

#: Supported macros and the five-field schedule each stands for (``None`` for
#: ``@reboot``, which runs at startup rather than on a schedule).
MACROS: dict[str, str | None] = {
    "@yearly": "0 0 1 1 *",
    "@annually": "0 0 1 1 *",
    "@monthly": "0 0 1 * *",
    "@weekly": "0 0 * * 0",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@hourly": "0 * * * *",
    "@reboot": None,
}

_BOUNDS: dict[str, tuple[int, int]] = {
    "minute": (0, 59),
    "hour": (0, 23),
    "day_of_month": (1, 31),
    "month": (1, 12),
    "day_of_week": (0, 7),
}

_MONTH_NAMES = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_DAY_NAMES = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")

_NAMES: dict[str, dict[str, int]] = {
    "month": {name: index for index, name in enumerate(_MONTH_NAMES, start=1)},
    "day_of_week": {name: index for index, name in enumerate(_DAY_NAMES)},
}


class CrontabLineError(ValueError):
    """Raised when a crontab line is malformed or a field is out of range."""


@dataclass(frozen=True)
class CrontabEntry:
    """A validated crontab line.

    ``macro`` is the macro used, or ``None`` for a five-field schedule.  The
    field tuples are empty only for ``@reboot``.
    """

    macro: str | None
    minute: tuple[int, ...]
    hour: tuple[int, ...]
    day_of_month: tuple[int, ...]
    month: tuple[int, ...]
    day_of_week: tuple[int, ...]
    command: str


def parse_crontab_line(line: str) -> CrontabEntry | None:
    """Parse one user crontab line.

    Returns ``None`` for blank and comment lines.  Raises
    :class:`CrontabLineError` for an invalid line and :class:`TypeError` when
    ``line`` is not a string.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be a str, not {type(line).__name__}")
    body = line.rstrip("\r\n")
    if "\n" in body or "\r" in body:
        raise CrontabLineError("line must not contain embedded line breaks")
    stripped = body.strip()
    if not stripped or stripped.startswith("#"):
        return None

    if stripped.startswith("@"):
        parts = stripped.split(None, 1)
        macro = parts[0].lower()
        if macro not in MACROS:
            raise CrontabLineError(f"unknown macro {parts[0]!r}")
        command = _command(parts)
        expansion = MACROS[macro]
        if expansion is None:
            return CrontabEntry(macro, (), (), (), (), (), command)
        fields = _parse_fields(expansion.split())
        return CrontabEntry(macro, *fields, command)

    parts = stripped.split(None, len(FIELD_NAMES))
    if len(parts) < len(FIELD_NAMES):
        raise CrontabLineError(
            f"expected {len(FIELD_NAMES)} schedule fields and a command, got {len(parts)} field(s)"
        )
    command = _command(parts[len(FIELD_NAMES) - 1 :])
    fields = _parse_fields(parts[: len(FIELD_NAMES)])
    return CrontabEntry(None, *fields, command)


def is_valid_crontab_line(line: str) -> bool:
    """Return ``True`` when ``line`` is a valid schedule, blank or comment line.

    Raises :class:`TypeError` when ``line`` is not a string.
    """
    try:
        parse_crontab_line(line)
    except CrontabLineError:
        return False
    return True


def _command(parts: list[str]) -> str:
    """Return the command from ``[last_schedule_token, rest_of_line]``."""
    if len(parts) < 2 or not parts[1].strip():
        raise CrontabLineError("missing command")
    return parts[1].strip()


def _parse_fields(tokens: list[str]) -> list[tuple[int, ...]]:
    return [_parse_field(name, token) for name, token in zip(FIELD_NAMES, tokens)]


def _parse_field(field: str, token: str) -> tuple[int, ...]:
    low, high = _BOUNDS[field]
    values: set[int] = set()
    for item in token.split(","):
        if not item:
            raise CrontabLineError(f"{field}: empty list item in {token!r}")
        values.update(_parse_item(field, item, low, high))
    if field == "day_of_week" and 7 in values:
        values.discard(7)
        values.add(0)
    return tuple(sorted(values))


def _parse_item(field: str, item: str, low: int, high: int) -> range:
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not step_text.isascii() or not step_text.isdecimal() or int(step_text) == 0:
            raise CrontabLineError(f"{field}: step must be a positive integer in {item!r}")
        step = int(step_text)

    if base == "*":
        return range(low, high + 1, step)
    if "-" in base:
        start_text, _, end_text = base.partition("-")
        start = _parse_value(field, start_text, low, high)
        end = _parse_value(field, end_text, low, high)
        if start > end:
            raise CrontabLineError(f"{field}: range start exceeds end in {item!r}")
        return range(start, end + 1, step)
    if slash:
        raise CrontabLineError(f"{field}: step requires '*' or a range in {item!r}")
    value = _parse_value(field, base, low, high)
    return range(value, value + 1)


def _parse_value(field: str, text: str, low: int, high: int) -> int:
    names = _NAMES.get(field, {})
    if text.lower() in names:
        return names[text.lower()]
    if not text.isascii() or not text.isdecimal():
        raise CrontabLineError(f"{field}: invalid value {text!r}")
    value = int(text)
    if not low <= value <= high:
        raise CrontabLineError(f"{field}: value {value} out of range {low}-{high}")
    return value
