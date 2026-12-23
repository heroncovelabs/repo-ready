"""Validate a single user crontab entry.

``validate_crontab_line(line)`` checks one line of a user crontab (the kind
edited with ``crontab -e``, which has no user column) and returns a
:class:`CrontabEntry`.  Nothing is read from disk or executed.

Accepted forms
--------------
``minute hour day-of-month month day-of-week command``
``@daily command`` (same schedule as ``0 0 * * *``)
``@hourly command`` (same schedule as ``0 * * * *``)

No other ``@`` macro is supported.  Macros are lowercase.  Spaces and tabs
separate the parts, and one trailing line ending is ignored.  The command is
required and is returned as written.

Each schedule field is a comma-separated list of items.  An item is ``*``, a
value or an ascending ``start-end`` range; ``*`` and ranges may carry a
``/step``.  The allowed values are:

============  =====  ==================
field         range  names
============  =====  ==================
minute        0-59
hour          0-23
day-of-month  1-31
month         1-12   ``jan`` to ``dec``
day-of-week   0-7    ``sun`` to ``sat``
============  =====  ==================

Names are case-insensitive.  Both ``0`` and ``7`` mean Sunday.  A step must be
between 1 and the largest value of its field.  Calendar combinations such as
30 February are not checked, because each field is validated on its own.

Errors
------
``TypeError`` when the line is not a string and ``ValueError`` for anything
else that is invalid, including blank lines, comments and environment
assignments, which are not schedule entries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["CrontabEntry", "validate_crontab_line"]

_MACROS = {
    "@daily": ("0", "0", "*", "*", "*"),
    "@hourly": ("0", "*", "*", "*", "*"),
}

_MONTH_NAMES = {
    name: number
    for number, name in enumerate(
        "jan feb mar apr may jun jul aug sep oct nov dec".split(), start=1
    )
}
_DAY_NAMES = {
    name: number
    for number, name in enumerate("sun mon tue wed thu fri sat".split())
}

_TOKEN = re.compile(r"[^ \t]+")
_NUMBER = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class _Field:
    """The name and allowed values of one schedule field."""

    name: str
    minimum: int
    maximum: int
    names: dict[str, int]


_FIELDS = (
    _Field("minute", 0, 59, {}),
    _Field("hour", 0, 23, {}),
    _Field("day-of-month", 1, 31, {}),
    _Field("month", 1, 12, _MONTH_NAMES),
    _Field("day-of-week", 0, 7, _DAY_NAMES),
)


@dataclass(frozen=True)
class CrontabEntry:
    """A valid crontab entry.

    The schedule fields hold the text written in the line; for a macro entry
    they hold the equivalent five fields and ``macro`` names the macro.
    """

    minute: str
    hour: str
    day_of_month: str
    month: str
    day_of_week: str
    command: str
    macro: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        """Return a JSON-ready view of the entry."""
        return {
            "minute": self.minute,
            "hour": self.hour,
            "day_of_month": self.day_of_month,
            "month": self.month,
            "day_of_week": self.day_of_week,
            "command": self.command,
            "macro": self.macro,
        }


def validate_crontab_line(line: str) -> CrontabEntry:
    """Validate one user crontab entry and return its parts.

    Raises ``TypeError`` if ``line`` is not a string and ``ValueError`` if it
    is not a valid entry.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be a string, got {type(line).__name__}")
    text = line.removesuffix("\n").removesuffix("\r")
    if "\n" in text or "\r" in text:
        raise ValueError("line must hold a single entry")

    tokens = list(_TOKEN.finditer(text))
    if not tokens:
        raise ValueError("line is blank")
    first = tokens[0].group()
    if first.startswith("#"):
        raise ValueError("line is a comment, not an entry")

    macro: str | None = None
    if first.startswith("@"):
        if first not in _MACROS:
            raise ValueError("unsupported macro; expected @daily or @hourly")
        macro = first
        schedule = _MACROS[first]
        command_index = 1
    else:
        command_index = len(_FIELDS)
        if len(tokens) < command_index:
            raise ValueError("schedule must have five fields")
        schedule = tuple(token.group() for token in tokens[:command_index])
        for value, field in zip(schedule, _FIELDS):
            _check_field(value, field)

    if len(tokens) <= command_index:
        raise ValueError("entry has no command")
    command = text[tokens[command_index].start() :]
    return CrontabEntry(*schedule, command=command, macro=macro)


def _check_field(text: str, field: _Field) -> None:
    """Raise ``ValueError`` unless every list item of ``text`` is valid."""
    for item in text.split(","):
        base, slash, step = item.partition("/")
        start, dash, end = base.partition("-")
        if base != "*":
            low = _value(start, field)
            if dash and _value(end, field) < low:
                raise ValueError(f"{field.name} range is reversed")
        if slash:
            if base != "*" and not dash:
                raise ValueError(f"{field.name} step needs '*' or a range")
            if not _in_range(step, 1, field.maximum):
                raise ValueError(
                    f"{field.name} step must be a number from 1 to {field.maximum}"
                )


def _value(text: str, field: _Field) -> int:
    """Return the number that ``text`` stands for in ``field``."""
    named = field.names.get(text.lower()) if text.isascii() else None
    if named is not None:
        return named
    if not _in_range(text, field.minimum, field.maximum):
        raise ValueError(
            f"{field.name} value is invalid or outside "
            f"{field.minimum}-{field.maximum}"
        )
    return int(text)


def _in_range(text: str, minimum: int, maximum: int) -> bool:
    """``True`` if ``text`` is an ASCII number within the bounds."""
    if not _NUMBER.fullmatch(text):
        return False
    # Compare lengths first so that huge digit strings are never converted.
    digits = text.lstrip("0") or "0"
    return len(digits) <= len(str(maximum)) and minimum <= int(digits) <= maximum
