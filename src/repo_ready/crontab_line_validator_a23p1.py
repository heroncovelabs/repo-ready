"""Validate user crontab entries.

Pure standard library.  :func:`validateCrontabLine` takes one line of a user
crontab and returns a :class:`CrontabLineResult` holding the parsed schedule,
the command and a tuple of human-readable ``errors``.  The line is valid when
``errors`` is empty (see :attr:`CrontabLineResult.ok`).

Supported schedules
-------------------
- Macros: :data:`MACROS` (``@hourly`` and ``@daily``).  Any other ``@`` token
  is reported as an unsupported macro.
- Five fields ``minute hour day-of-month month day-of-week`` followed by the
  command.  Each field is a comma-separated list of entries; an entry is ``*``,
  ``N``, ``N-M`` or any of these with a ``/STEP`` suffix (``*/15``, ``N/5``,
  ``N-M/2``).  Values must lie within :data:`FIELD_RANGES`; day-of-week accepts
  ``0`` to ``7`` where both ``0`` and ``7`` mean Sunday.  Ranges must ascend
  and steps must be at least ``1``.  Names such as ``MON`` are not supported.

Malformed content (bad field, out-of-range value, missing command) is reported
in ``errors``.  Input that is not a single non-empty, non-comment line raises
:class:`TypeError` (not text) or :class:`ValueError` (empty, comment or several
lines).  Error messages quote only the offending schedule text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "FIELD_NAMES",
    "FIELD_RANGES",
    "MACROS",
    "CrontabLineResult",
    "validateCrontabLine",
    "validate_crontab_line",
]

#: Supported schedule macros.
MACROS: tuple[str, ...] = ("@hourly", "@daily")

#: Names of the five schedule fields, in order.
FIELD_NAMES: tuple[str, ...] = ("minute", "hour", "day-of-month", "month", "day-of-week")

#: Inclusive ``(low, high)`` bounds of each schedule field, in order.
FIELD_RANGES: tuple[tuple[int, int], ...] = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))

_DIGITS_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CrontabLineResult:
    """Result of :func:`validateCrontabLine`.

    ``schedule`` is the macro or the five schedule fields joined by single
    spaces; ``command`` is the remainder of the line (``""`` when missing).
    """

    line: str
    schedule: str
    command: str
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the line has no errors."""
        return not self.errors


def _item_error(name: str, item: str, low: int, high: int) -> str | None:
    if not item:
        return f"{name}: empty list entry"
    body, slash, step = item.partition("/")
    if slash:
        if not _DIGITS_RE.fullmatch(step):
            return f"{name}: invalid step {step!r}"
        if int(step) < 1:
            return f"{name}: step must be at least 1"
    if body == "*":
        return None
    start_text, dash, end_text = body.partition("-")
    if not _DIGITS_RE.fullmatch(start_text) or (dash and not _DIGITS_RE.fullmatch(end_text)):
        return f"{name}: invalid value {body!r}"
    start = int(start_text)
    if dash:
        end = int(end_text)
    elif slash:
        end = high
    else:
        end = start
    if start < low or start > high or end > high:
        return f"{name}: value out of range {low}-{high} in {item!r}"
    if start > end:
        return f"{name}: descending range {item!r}"
    return None


def _field_errors(name: str, text: str, low: int, high: int) -> list[str]:
    errors: list[str] = []
    for item in text.split(","):
        error = _item_error(name, item, low, high)
        if error is not None:
            errors.append(error)
    return errors


def validateCrontabLine(line: str) -> CrontabLineResult:
    """Validate one user crontab ``line``; see the module docstring."""
    if not isinstance(line, str):
        raise TypeError(f"crontab line must be a string, got {type(line).__name__}")
    if "\n" in line or "\r" in line:
        raise ValueError("crontab line must be a single line")
    stripped = line.strip()
    if not stripped:
        raise ValueError("crontab line is empty")
    if stripped.startswith("#"):
        raise ValueError("crontab line is a comment")

    parts = stripped.split(None, 5)
    errors: list[str] = []
    if parts[0].startswith("@"):
        macro = parts[0]
        schedule = macro
        command = stripped[len(macro) :].strip()
        if macro not in MACROS:
            errors.append(f"unsupported macro: {macro}")
    else:
        if len(parts) < 5:
            errors.append(f"expected 5 schedule fields, got {len(parts)}")
            return CrontabLineResult(line, "", "", tuple(errors))
        fields = parts[:5]
        command = parts[5] if len(parts) == 6 else ""
        schedule = " ".join(fields)
        for name, text, (low, high) in zip(FIELD_NAMES, fields, FIELD_RANGES):
            errors.extend(_field_errors(name, text, low, high))
    if not command:
        errors.append("missing command")
    return CrontabLineResult(line, schedule, command, tuple(errors))


validate_crontab_line = validateCrontabLine
