"""Deterministic RFC-4180 CSV validation against declarative column type schemas.

:func:`validate_csv` parses CSV text with its own strict parser (the stdlib
:mod:`csv` module silently accepts malformed quoting) and checks every field
against a :class:`ColumnSpec`.  All problems are collected rather than raised,
each with its exact record, physical line and column.

Parsing follows RFC 4180: fields are comma separated, a field may be enclosed in
double quotes (and then may contain commas, line breaks and ``""`` escapes),
spaces are part of the field, and the final line break is optional.  As the one
relaxation, a bare LF is accepted as a record terminator alongside CRLF.  A
leading byte order mark is ignored.  Callers reading files should open them
with ``newline=""`` so that line breaks reach the parser unchanged.

Accepted values, never trimmed and ASCII only:

- ``int``: an optional sign followed by digits;
- ``decimal``: an optional sign, digits with an optional fraction and exponent
  (``NaN`` and ``Infinity`` are rejected);
- ``bool``: ``true``, ``false`` (any letter case), ``1`` or ``0``;
- ``date``: a real calendar date written as ``YYYY-MM-DD``.

An empty field (quoted or not) is an error unless its column is ``nullable``,
in which case it converts to ``None``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_UNQUOTED_RE = re.compile(r'[^,"\r\n]*')
_SKIP_RE = re.compile(r"[^,\r\n]*")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_DECIMAL_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOLS = {"true": True, "false": False, "1": True, "0": False}

Value = int | Decimal | bool | date | None


def _parse_int(text: str) -> int:
    if not _INT_RE.fullmatch(text):
        raise ValueError(text)
    return int(text)  # also raises ValueError beyond the int digit limit


def _parse_decimal(text: str) -> Decimal:
    if not _DECIMAL_RE.fullmatch(text):
        raise ValueError(text)
    try:
        value = Decimal(text)
    except InvalidOperation as exc:  # exponent outside the supported range
        raise ValueError(text) from exc
    if not value.is_finite():
        raise ValueError(text)
    return value


def _parse_bool(text: str) -> bool:
    try:
        return _BOOLS[text.lower()]
    except KeyError:
        raise ValueError(text) from None


def _parse_date(text: str) -> date:
    if not _DATE_RE.fullmatch(text):
        raise ValueError(text)
    return date.fromisoformat(text)


_PARSERS: dict[str, Callable[[str], Value]] = {
    "int": _parse_int,
    "decimal": _parse_decimal,
    "bool": _parse_bool,
    "date": _parse_date,
}
COLUMN_TYPES = tuple(_PARSERS)


@dataclass(frozen=True)
class ColumnSpec:
    """One schema column; ``type`` is one of :data:`COLUMN_TYPES`."""

    name: str
    type: str
    nullable: bool = False

    def __post_init__(self) -> None:
        if self.type not in _PARSERS:
            raise ValueError(
                f"unknown column type {self.type!r}; expected one of {', '.join(COLUMN_TYPES)}"
            )


@dataclass(frozen=True)
class CsvError:
    """A single validation problem.

    ``row`` is the 1-based record number (the header, if any, is row 1) and
    ``line`` the 1-based physical line on which that record starts; they differ
    once a quoted field spans lines.  ``column`` is the 1-based field position,
    ``column_name`` the schema name at that position (``None`` past the end of
    the schema) and ``value`` the offending text where one exists.

    ``code`` is one of ``stray_quote``, ``data_after_quote``,
    ``unterminated_quote``, ``bare_cr``, ``missing_header``,
    ``header_mismatch``, ``field_count``, ``missing_value`` or ``invalid_type``.
    """

    row: int
    line: int
    column: int
    column_name: str | None
    code: str
    message: str
    value: str | None = None


@dataclass(frozen=True)
class CsvValidationReport:
    """Result of :func:`validate_csv`.

    ``row_count`` counts the data records examined.  ``rows`` holds the
    converted values of the fully valid ones, in input order.  ``errors`` is
    ordered by row, then by position within the row.
    """

    row_count: int
    rows: tuple[tuple[Value, ...], ...]
    errors: tuple[CsvError, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when no error was found."""
        return not self.errors


@dataclass(frozen=True)
class _Record:
    line: int
    fields: list[str]
    # (1-based column, code, message) for each syntax error in the record.
    problems: list[tuple[int, str, str]]


def _records(text: str) -> Iterator[_Record]:
    """Split ``text`` into records, noting RFC-4180 syntax errors on each."""
    pos = 0
    line = 1
    end = len(text)
    while pos < end:
        start_line = line
        fields: list[str] = []
        problems: list[tuple[int, str, str]] = []
        while True:
            column = len(fields) + 1
            if text.startswith('"', pos):
                pos += 1
                chunks: list[str] = []
                while True:
                    quote = text.find('"', pos)
                    if quote < 0:
                        chunks.append(text[pos:])
                        pos = end
                        problems.append(
                            (column, "unterminated_quote", "quoted field is never closed")
                        )
                        break
                    chunks.append(text[pos:quote])
                    pos = quote + 1
                    if not text.startswith('"', pos):
                        break
                    chunks.append('"')
                    pos += 1
                field = "".join(chunks)
                line += field.count("\n")
                if pos < end and text[pos] not in ",\r\n":
                    problems.append(
                        (column, "data_after_quote", "unexpected data after closing quote")
                    )
                    pos = _SKIP_RE.match(text, pos).end()
            else:
                match = _UNQUOTED_RE.match(text, pos)
                field = match.group()
                pos = match.end()
                if text.startswith('"', pos):
                    problems.append((column, "stray_quote", "quote inside unquoted field"))
                    pos = _SKIP_RE.match(text, pos).end()
            fields.append(field)

            if text.startswith(",", pos):
                pos += 1
                continue
            if text.startswith("\r\n", pos):
                pos += 2
                line += 1
            elif text.startswith("\n", pos):
                pos += 1
                line += 1
            elif text.startswith("\r", pos):
                problems.append((column, "bare_cr", "carriage return without line feed"))
                pos += 1
                line += 1
            break
        yield _Record(start_line, fields, problems)


def validate_csv(
    text: str,
    schema: Sequence[ColumnSpec],
    *,
    has_header: bool = True,
) -> CsvValidationReport:
    """Validate CSV ``text`` against ``schema`` and collect every error.

    With ``has_header`` (the default) the first record must list the schema's
    column names exactly and in order; if it does not, only the header errors
    are reported (``row_count`` is 0) because data positions cannot be trusted.

    A record with a syntax error or the wrong number of fields is reported and
    not type checked.  After an unterminated quote the rest of the input belongs
    to that field.  An empty line is a record holding one empty field.

    Raises :class:`ValueError` if the schema is empty or repeats a column name.
    """
    columns = tuple(schema)
    if not columns:
        raise ValueError("schema must define at least one column")
    names = [column.name for column in columns]
    if len(set(names)) != len(names):
        raise ValueError("schema column names must be unique")

    records = enumerate(_records(text.removeprefix(_BOM)), start=1)
    errors: list[CsvError] = []
    rows: list[tuple[Value, ...]] = []
    row_count = 0

    if has_header:
        first = next(records, None)
        if first is None:
            errors.append(
                CsvError(1, 1, 1, names[0], "missing_header", "input has no header row")
            )
        else:
            errors.extend(_check_header(first[1], names))
        if errors:
            return CsvValidationReport(0, (), tuple(errors))

    for row, record in records:
        row_count += 1
        found = _syntax_errors(row, record, names) or _count_errors(row, record, names)
        if found:
            errors.extend(found)
            continue
        values: list[Value] = []
        valid = True
        for index, (spec, raw) in enumerate(zip(columns, record.fields), start=1):
            if not raw:
                if spec.nullable:
                    values.append(None)
                    continue
                code, message = "missing_value", f"{spec.type} value is required"
            else:
                try:
                    values.append(_PARSERS[spec.type](raw))
                    continue
                except ValueError:
                    code, message = "invalid_type", f"value is not a valid {spec.type}"
            valid = False
            errors.append(CsvError(row, record.line, index, spec.name, code, message, raw))
        if valid:
            rows.append(tuple(values))

    return CsvValidationReport(row_count, tuple(rows), tuple(errors))


def _name_at(names: list[str], column: int) -> str | None:
    return names[column - 1] if column <= len(names) else None


def _syntax_errors(row: int, record: _Record, names: list[str]) -> list[CsvError]:
    return [
        CsvError(row, record.line, column, _name_at(names, column), code, message)
        for column, code, message in record.problems
    ]


def _count_errors(row: int, record: _Record, names: list[str]) -> list[CsvError]:
    """Report a wrong field count at the first missing or surplus position."""
    actual, expected = len(record.fields), len(names)
    if actual == expected:
        return []
    column = min(actual, expected) + 1
    message = f"expected {expected} fields, found {actual}"
    return [CsvError(row, record.line, column, _name_at(names, column), "field_count", message)]


def _check_header(record: _Record, names: list[str]) -> list[CsvError]:
    found = _syntax_errors(1, record, names) or _count_errors(1, record, names)
    if found:
        return found
    return [
        CsvError(
            1,
            record.line,
            index,
            name,
            "header_mismatch",
            f"expected header {name!r}",
            actual,
        )
        for index, (name, actual) in enumerate(zip(names, record.fields), start=1)
        if name != actual
    ]
