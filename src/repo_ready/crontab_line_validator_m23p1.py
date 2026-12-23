"""Validate user crontab lines.

Pure standard library.  :func:`parse_crontab_line` accepts one line of a user
crontab (as edited with ``crontab -e``) in either form::

    @daily /usr/local/bin/backup
    */15 9-17 * * mon-fri /usr/bin/poll --quiet

A schedule is a macro (see :data:`MACROS`) or five whitespace separated fields
(minute, hour, day of month, month, day of week).  Each field is ``*`` or a
comma separated list of values, ``a-b`` ranges and ``/step`` suffixes, using
the bounds in :data:`FIELD_SPECS`.  Months and weekdays also accept
three-letter English names, and weekday ``7`` is an alias for Sunday (``0``).

Blank lines and ``#`` comments parse to ``None``.  Any other line that is not
a valid entry, including one with an out-of-range field or no command, raises
:class:`CrontabLineError`; :func:`validate_crontab_line` returns that error's
message instead of raising.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "FIELD_SPECS",
    "MACROS",
    "CrontabEntry",
    "CrontabLineError",
    "FieldSpec",
    "parse_crontab_line",
    "parse_field",
    "validate_crontab_line",
]


@dataclass(frozen=True)
class FieldSpec:
    """Name, inclusive bounds and accepted names of one schedule field."""

    name: str
    minimum: int
    maximum: int
    names: tuple[str, ...] = ()


#: The five schedule fields in crontab order.
FIELD_SPECS: tuple[FieldSpec, ...] = (
    FieldSpec("minute", 0, 59),
    FieldSpec("hour", 0, 23),
    FieldSpec("day of month", 1, 31),
    FieldSpec(
        "month", 1, 12,
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
    ),
    FieldSpec("day of week", 0, 7, ("sun", "mon", "tue", "wed", "thu", "fri", "sat")),
)

#: Schedule macro to its five-field equivalent; ``@reboot`` has none.
MACROS: dict[str, str | None] = {
    "@reboot": None,
    "@yearly": "0 0 1 1 *",
    "@annually": "0 0 1 1 *",
    "@monthly": "0 0 1 * *",
    "@weekly": "0 0 * * 0",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@hourly": "0 * * * *",
}


class CrontabLineError(ValueError):
    """Raised when a crontab line is not a valid entry."""


@dataclass(frozen=True)
class CrontabEntry:
    """One parsed crontab entry.

    ``schedule`` is the macro or the five fields joined by single spaces,
    ``macro`` is the lowercased macro or ``None``, and ``fields`` holds the
    sorted values each field matches (empty for ``@reboot``), with weekday
    ``7`` folded into ``0``.
    """

    schedule: str
    command: str
    macro: str | None
    fields: tuple[tuple[int, ...], ...]


def _parse_value(text: str, spec: FieldSpec) -> int:
    lowered = text.lower()
    if lowered in spec.names:
        return spec.names.index(lowered) + spec.minimum
    if not text.isascii() or not text.isdigit():
        raise CrontabLineError(f"{spec.name}: {text!r} is not a number")
    value = int(text)
    if not spec.minimum <= value <= spec.maximum:
        raise CrontabLineError(
            f"{spec.name}: {value} is out of range {spec.minimum}-{spec.maximum}"
        )
    return value


def _parse_item(item: str, spec: FieldSpec) -> range:
    base, slash, step_text = item.partition("/")
    step = 1
    if slash:
        if not step_text.isascii() or not step_text.isdigit():
            raise CrontabLineError(f"{spec.name}: step {step_text!r} is not a number")
        step = int(step_text)
        if step == 0:
            raise CrontabLineError(f"{spec.name}: step must be at least 1")
    if base == "*":
        return range(spec.minimum, spec.maximum + 1, step)
    start_text, dash, end_text = base.partition("-")
    start = _parse_value(start_text, spec)
    if dash:
        end = _parse_value(end_text, spec)
        if start > end:
            raise CrontabLineError(f"{spec.name}: range {base!r} runs backwards")
    else:
        # As in Vixie cron, ``n/step`` runs from ``n`` to the field maximum.
        end = spec.maximum if slash else start
    return range(start, end + 1, step)


def parse_field(text: str, spec: FieldSpec) -> tuple[int, ...]:
    """Return the sorted values matched by one schedule field.

    Raises :class:`CrontabLineError` for malformed syntax, out-of-range
    values, zero steps and backwards ranges.
    """
    if not text:
        raise CrontabLineError(f"{spec.name}: field is empty")
    values: set[int] = set()
    for item in text.split(","):
        if not item:
            raise CrontabLineError(f"{spec.name}: empty list item in {text!r}")
        values.update(_parse_item(item, spec))
    if spec.name == "day of week" and 7 in values:
        values.discard(7)
        values.add(0)
    return tuple(sorted(values))


def _parse_fields(schedule: list[str]) -> tuple[tuple[int, ...], ...]:
    return tuple(parse_field(text, spec) for text, spec in zip(schedule, FIELD_SPECS))


def parse_crontab_line(line: str) -> CrontabEntry | None:
    """Parse one crontab line into a :class:`CrontabEntry`.

    Returns ``None`` for blank and comment lines.  Raises :class:`TypeError`
    when ``line`` is not a string and :class:`CrontabLineError` when it is not
    a valid entry.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be a string, got {type(line).__name__}")
    stripped = line.strip()
    if "\n" in stripped or "\r" in stripped:
        raise CrontabLineError("line must not contain line breaks")
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("@"):
        macro, *rest = stripped.split(None, 1)
        macro = macro.lower()
        if macro not in MACROS:
            raise CrontabLineError(f"unknown macro {macro!r}")
        command = rest[0].strip() if rest else ""
        if not command:
            raise CrontabLineError(f"{macro} entry has no command")
        expansion = MACROS[macro]
        fields = _parse_fields(expansion.split()) if expansion is not None else ()
        return CrontabEntry(macro, command, macro, fields)
    parts = stripped.split(None, 5)
    if len(parts) < 6:
        raise CrontabLineError(
            f"expected 5 schedule fields and a command, got {len(parts)} item(s)"
        )
    schedule, command = parts[:5], parts[5].strip()
    return CrontabEntry(" ".join(schedule), command, None, _parse_fields(schedule))


def validate_crontab_line(line: str) -> str | None:
    """Return why ``line`` is not a valid crontab line, or ``None`` if it is.

    Blank and comment lines are valid.  Raises :class:`TypeError` when
    ``line`` is not a string.
    """
    try:
        parse_crontab_line(line)
    except CrontabLineError as error:
        return str(error)
    return None
