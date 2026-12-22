"""Validate user crontab entries.

A user crontab line is either blank, a comment (first non-blank character is
``#``), or a job.  A job is one of:

* a macro schedule followed by a command, e.g. ``@daily /usr/bin/backup``.
  Supported macros are ``@reboot``, ``@yearly``, ``@annually``, ``@monthly``,
  ``@weekly``, ``@daily``, ``@midnight`` and ``@hourly`` (case-sensitive);
* five whitespace-separated time fields followed by a command, e.g.
  ``*/15 9-17 * * mon-fri /usr/bin/poll``.

Field ranges
------------
=============  ===========  ======================
field          range        names
=============  ===========  ======================
minute         0-59
hour           0-23
day of month   1-31
month          1-12         ``jan`` .. ``dec``
day of week    0-7          ``sun`` .. ``sat``
=============  ===========  ======================

Each field is a comma-separated list of items.  An item is ``*``, a single
value, or an inclusive range ``a-b`` with ``a <= b``; ``*`` and ranges may
carry a step ``/n`` with ``n >= 1``.  Names are case-insensitive and may be
used wherever a value is accepted.  In the day-of-week field both ``0`` and
``7`` mean Sunday; expanded values normalise ``7`` to ``0``.

Invalid input raises :class:`CrontabError` (a :class:`ValueError`) with a
message naming the offending field.  Only the standard library is used and all
results are deterministic.
"""

from dataclasses import dataclass

__all__ = [
    "FIELD_NAMES",
    "MACROS",
    "CrontabEntry",
    "CrontabError",
    "CrontabIssue",
    "expand_field",
    "parse_crontab_line",
    "validate_crontab",
]

MACROS = frozenset(
    {
        "@reboot",
        "@yearly",
        "@annually",
        "@monthly",
        "@weekly",
        "@daily",
        "@midnight",
        "@hourly",
    }
)

FIELD_NAMES = ("minute", "hour", "day of month", "month", "day of week")

_BOUNDS = {
    "minute": (0, 59),
    "hour": (0, 23),
    "day of month": (1, 31),
    "month": (1, 12),
    "day of week": (0, 7),
}

_MONTH_NAMES = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_DAY_NAMES = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")

_ALIASES = {
    "month": {name: index + 1 for index, name in enumerate(_MONTH_NAMES)},
    "day of week": {name: index for index, name in enumerate(_DAY_NAMES)},
}


class CrontabError(ValueError):
    """Raised when a crontab line or field is invalid."""


@dataclass(frozen=True)
class CrontabEntry:
    """A validated crontab job.

    ``schedule`` is the macro (e.g. ``"@daily"``) or the five time fields
    joined by single spaces.  ``fields`` holds the expanded, sorted values of
    each time field and is empty for macro schedules.
    """

    schedule: str
    command: str
    fields: tuple[tuple[int, ...], ...] = ()

    @property
    def is_macro(self) -> bool:
        return self.schedule.startswith("@")


@dataclass(frozen=True)
class CrontabIssue:
    """A problem found by :func:`validate_crontab` on a 1-based line."""

    line: int
    message: str


def _parse_value(token: str, field: str) -> int:
    aliases = _ALIASES.get(field, {})
    lowered = token.lower()
    if lowered in aliases:
        return aliases[lowered]
    if not token.isascii() or not token.isdigit():
        raise CrontabError(f"{field}: invalid value {token!r}")
    value = int(token)
    low, high = _BOUNDS[field]
    if not low <= value <= high:
        raise CrontabError(f"{field}: value {value} out of range {low}-{high}")
    return value


def _expand_item(item: str, field: str) -> set[int]:
    low, high = _BOUNDS[field]
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not step_text.isascii() or not step_text.isdigit():
            raise CrontabError(f"{field}: invalid step {step_text!r} in {item!r}")
        step = int(step_text)
        if step < 1:
            raise CrontabError(f"{field}: step must be at least 1 in {item!r}")
    if base == "*":
        start, end = low, high
    elif "-" in base:
        first, _, last = base.partition("-")
        start, end = _parse_value(first, field), _parse_value(last, field)
        if start > end:
            raise CrontabError(f"{field}: range start exceeds end in {item!r}")
    else:
        if slash:
            raise CrontabError(f"{field}: step requires '*' or a range in {item!r}")
        start = end = _parse_value(base, field)
    return set(range(start, end + 1, step))


def expand_field(text: str, field: str) -> tuple[int, ...]:
    """Return the sorted values matched by one time field.

    ``field`` must be one of :data:`FIELD_NAMES`.  Raises :class:`CrontabError`
    for malformed syntax or out-of-range values.
    """
    if field not in _BOUNDS:
        raise CrontabError(f"unknown field {field!r}")
    if not text:
        raise CrontabError(f"{field}: empty field")
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CrontabError(f"{field}: empty list item in {text!r}")
        values |= _expand_item(item, field)
    if field == "day of week" and 7 in values:
        values.discard(7)
        values.add(0)
    return tuple(sorted(values))


def parse_crontab_line(line: str) -> CrontabEntry | None:
    """Parse one user crontab line.

    Returns ``None`` for blank and comment lines and a :class:`CrontabEntry`
    for a valid job.  Raises :class:`CrontabError` for anything else.
    """
    if not isinstance(line, str):
        raise CrontabError(f"line must be a str, not {type(line).__name__}")
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("@"):
        parts = stripped.split(None, 1)
        macro = parts[0]
        if macro not in MACROS:
            raise CrontabError(f"unknown macro {macro!r}")
        if len(parts) < 2:
            raise CrontabError(f"missing command after {macro}")
        return CrontabEntry(schedule=macro, command=parts[1].strip())
    parts = stripped.split(None, len(FIELD_NAMES))
    if len(parts) <= len(FIELD_NAMES):
        raise CrontabError(
            f"expected {len(FIELD_NAMES)} time fields and a command, got {len(parts)} token(s)"
        )
    fields = parts[: len(FIELD_NAMES)]
    expanded = tuple(expand_field(text, name) for text, name in zip(fields, FIELD_NAMES))
    return CrontabEntry(schedule=" ".join(fields), command=parts[-1].strip(), fields=expanded)


def validate_crontab(text: str) -> list[CrontabIssue]:
    """Validate every line of a crontab and return issues in line order."""
    issues: list[CrontabIssue] = []
    for number, line in enumerate(text.splitlines(), start=1):
        try:
            parse_crontab_line(line)
        except CrontabError as exc:
            issues.append(CrontabIssue(line=number, message=str(exc)))
    return issues
