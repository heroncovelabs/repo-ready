"""Validate a single entry of a *user* crontab (``crontab -e``).

``validate_crontab_line`` accepts either form:

- ``minute hour day-of-month month day-of-week command``
- ``@daily command`` or ``@hourly command``

A user crontab has no user-name field, so everything after the schedule is the
command.  Other ``@`` macros are rejected.

Each schedule field is a comma-separated list whose items are ``*``, a value, or
a ``low-high`` range; ``*`` and ranges may carry a ``/step`` between 1 and the
field's maximum.  Month and day-of-week values may also be three-letter English
names in any case.  Day-of-week accepts both ``0`` and ``7`` for Sunday.

Blank lines, comments and environment assignments are not entries and do not
validate, so callers checking a whole file should skip them first.  The command
is never interpreted or executed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MACROS = ("@daily", "@hourly")

_SEPARATOR_RE = re.compile(r"[ \t]+")
_ITEM_RE = re.compile(
    r"(?P<span>\*|(?P<low>[0-9]+|[A-Za-z]+)(?:-(?P<high>[0-9]+|[A-Za-z]+))?)"
    r"(?:/(?P<step>[0-9]+))?"
)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_WEEKDAYS = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")


@dataclass(frozen=True)
class _Field:
    label: str
    minimum: int
    maximum: int
    names: tuple[str, ...] = ()

    def value(self, token: str) -> int | None:
        """Return the in-range number for ``token``, or ``None``."""
        if token.isdigit():
            # Bound the length so huge digit strings never reach ``int``.
            digits = token.lstrip("0") or "0"
            if len(digits) > len(str(self.maximum)):
                return None
            number = int(digits)
        elif token.lower() in self.names:
            number = self.minimum + self.names.index(token.lower())
        else:
            return None
        return number if self.minimum <= number <= self.maximum else None


_FIELDS = (
    _Field("minute", 0, 59),
    _Field("hour", 0, 23),
    _Field("day-of-month", 1, 31),
    _Field("month", 1, 12, _MONTHS),
    _Field("day-of-week", 0, 7, _WEEKDAYS),
)


@dataclass(frozen=True)
class CrontabLineResult:
    """Result of :func:`validate_crontab_line`.

    ``schedule`` holds the macro (one item) or the five fields as written, and
    ``command`` the rest of the line; both are empty when the line is too
    malformed to split.  ``errors`` lists problems in left-to-right order.
    """

    schedule: tuple[str, ...]
    command: str
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the line is a valid crontab entry."""
        return not self.errors


def validate_crontab_line(line: str) -> CrontabLineResult:
    """Validate one user crontab entry; a trailing line ending is ignored.

    Invalid input is reported through ``errors`` rather than raised.
    """
    text = line.removesuffix("\n").removesuffix("\r").strip(" \t")
    if any(char in text for char in "\n\r\0"):
        return _rejected("entry must be a single line without NUL characters")
    if not text or text.startswith("#"):
        return _rejected("blank line or comment is not a crontab entry")

    if text.startswith("@"):
        macro, *rest = _SEPARATOR_RE.split(text, maxsplit=1)
        schedule: tuple[str, ...] = (macro,)
        errors = []
        if macro not in MACROS:
            errors.append(f"unsupported macro: {macro!r}")
    else:
        parts = _SEPARATOR_RE.split(text, maxsplit=len(_FIELDS))
        if len(parts) < len(_FIELDS):
            return _rejected("expected 5 schedule fields followed by a command")
        schedule, rest = tuple(parts[: len(_FIELDS)]), parts[len(_FIELDS) :]
        errors = [
            f"invalid {field.label} field: {token!r}"
            for field, token in zip(_FIELDS, schedule)
            if not _is_valid_field(field, token)
        ]

    command = rest[0] if rest else ""
    if not command:
        errors.append("missing command")
    return CrontabLineResult(schedule, command, tuple(errors))


def _rejected(message: str) -> CrontabLineResult:
    return CrontabLineResult((), "", (message,))


def _is_valid_field(field: _Field, token: str) -> bool:
    return all(_is_valid_item(field, item) for item in token.split(","))


def _is_valid_item(field: _Field, item: str) -> bool:
    match = _ITEM_RE.fullmatch(item)
    if not match:
        return False
    span, low, high, step = match.group("span", "low", "high", "step")
    if step is not None:
        # A step only makes sense over ``*`` or a range.
        if span != "*" and high is None:
            return False
        if not _Field("step", 1, field.maximum).value(step):
            return False
    if span == "*":
        return True
    start = field.value(low)
    if start is None:
        return False
    if high is None:
        return True
    end = field.value(high)
    # ``sun`` closing a range means 7, as in ``mon-sun``.
    if end == 0 and high.lower() == "sun":
        end = 7
    return end is not None and start <= end
