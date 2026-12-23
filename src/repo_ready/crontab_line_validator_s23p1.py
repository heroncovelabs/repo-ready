"""Validate a single user crontab entry.

Pure standard library.  :func:`validateCrontabLine` takes the text of one
crontab line and returns a :class:`CrontabLineReport` whose ``findings`` tuple
is empty when the line is a valid entry.

Accepted entries
----------------
- A macro entry: one of :data:`MACROS` (``@hourly`` or ``@daily``) followed by
  a non-empty command.
- A schedule entry: five whitespace-separated fields followed by a non-empty
  command.  The fields are, in order, minute (0-59), hour (0-23),
  day of month (1-31), month (1-12) and day of week (0-7, where 0 and 7 are
  Sunday).

Each schedule field is a comma-separated list of items.  An item is ``*``, a
number, an inclusive range ``a-b`` or any of those followed by ``/step`` where
``step`` is a positive integer.  ``a-b`` must not descend.  Names such as
``MON`` are not supported and are reported as invalid values.

Findings
--------
Each finding has a ``field`` (``"line"``, ``"schedule"``, ``"command"``, or the
schedule field name) and a ``message``.  Messages never echo the command, so
commands pasted into a crontab are not repeated in reports.  Findings are
reported in field order, one per field.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "MACROS",
    "SCHEDULE_FIELDS",
    "MACRO_KIND",
    "SCHEDULE_KIND",
    "CrontabFinding",
    "CrontabLineReport",
    "validateCrontabLine",
    "validate_crontab_line",
]

#: Supported macro entries.
MACROS: tuple[str, ...] = ("@hourly", "@daily")

#: Schedule field names with their inclusive ``(low, high)`` bounds, in order.
SCHEDULE_FIELDS: tuple[tuple[str, int, int], ...] = (
    ("minute", 0, 59),
    ("hour", 0, 23),
    ("day_of_month", 1, 31),
    ("month", 1, 12),
    ("day_of_week", 0, 7),
)

#: Values of :attr:`CrontabLineReport.kind`.
MACRO_KIND = "macro"
SCHEDULE_KIND = "schedule"

_NUMBER_RE = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class CrontabFinding:
    """One reason a crontab line is rejected; see the module docstring."""

    field: str
    message: str


@dataclass(frozen=True)
class CrontabLineReport:
    """Result of :func:`validateCrontabLine`.

    ``kind`` is :data:`MACRO_KIND` or :data:`SCHEDULE_KIND` for a valid line and
    ``""`` for a rejected one.
    """

    kind: str
    findings: tuple[CrontabFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the line is a valid entry."""
        return not self.findings


def _item_error(item: str, low: int, high: int) -> str | None:
    """Return why one comma-separated schedule item is invalid, or ``None``."""
    if not item:
        return "empty list item"
    base, slash, step = item.partition("/")
    if slash and (not _NUMBER_RE.fullmatch(step) or int(step) < 1):
        return f"invalid step {step!r}"
    if base == "*":
        return None
    start, dash, end = base.partition("-")
    if not _NUMBER_RE.fullmatch(start) or (dash and not _NUMBER_RE.fullmatch(end)):
        return f"invalid value {base!r}"
    first = int(start)
    if first < low or first > high:
        return f"value out of range {low}-{high} in {item!r}"
    if dash and int(end) > high:
        return f"value out of range {low}-{high} in {item!r}"
    if dash and first > int(end):
        return f"descending range {base!r}"
    return None


def _field_finding(name: str, text: str, low: int, high: int) -> CrontabFinding | None:
    for item in text.split(","):
        error = _item_error(item, low, high)
        if error is not None:
            return CrontabFinding(name, f"{name}: {error}")
    return None


def validateCrontabLine(line: str) -> CrontabLineReport:
    """Validate one crontab line; see the module docstring."""
    if not isinstance(line, str):
        raise TypeError(f"line must be a string, got {type(line).__name__}")
    text = line.strip()
    if not text:
        return CrontabLineReport("", (CrontabFinding("line", "line is empty"),))
    if text.startswith("#"):
        return CrontabLineReport("", (CrontabFinding("line", "comment lines are not entries"),))

    if text.startswith("@"):
        macro, *rest = text.split(None, 1)
        if macro not in MACROS:
            return CrontabLineReport("", (CrontabFinding("schedule", f"unsupported macro {macro!r}"),))
        if not rest:
            return CrontabLineReport("", (CrontabFinding("command", "command is missing"),))
        return CrontabLineReport(MACRO_KIND, ())

    tokens = text.split(None, len(SCHEDULE_FIELDS))
    if len(tokens) < len(SCHEDULE_FIELDS):
        message = f"expected {len(SCHEDULE_FIELDS)} schedule fields, got {len(tokens)} token(s)"
        return CrontabLineReport("", (CrontabFinding("line", message),))

    findings: list[CrontabFinding] = []
    for (name, low, high), text_field in zip(SCHEDULE_FIELDS, tokens):
        finding = _field_finding(name, text_field, low, high)
        if finding is not None:
            findings.append(finding)
    if len(tokens) == len(SCHEDULE_FIELDS):
        findings.append(CrontabFinding("command", "command is missing"))
    if findings:
        return CrontabLineReport("", tuple(findings))
    return CrontabLineReport(SCHEDULE_KIND, ())


validate_crontab_line = validateCrontabLine
