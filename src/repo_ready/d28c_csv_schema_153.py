"""CSV header and row schema validation (variant d28c-153).

The module checks CSV header rows for required columns, coerces cell text to
typed Python values and reports row-level errors in a deterministic order.
Only the standard library is used.

Public API:

- :class:`ColumnSpec` describes one column (name, kind, required).
- :func:`check_header` returns the columns that are missing or duplicated.
- :func:`coerce_value` converts one cell string to the column's kind.
- :func:`validate_rows` validates already-split rows against a schema.
- :func:`validate_csv_text` parses CSV text and validates it.

Errors in the input *schema* or *arguments* raise :class:`SchemaError`
(a ``ValueError``).  Bad cell values never raise: they are collected as
:class:`RowError` records in the returned :class:`ValidationReport`.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

__all__ = [
    "KINDS",
    "ColumnSpec",
    "RowError",
    "SchemaError",
    "ValidationReport",
    "check_header",
    "coerce_value",
    "validate_csv_text",
    "validate_rows",
]

KINDS: Tuple[str, ...] = ("str", "int", "float", "bool")

_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_TRUE_WORDS = frozenset({"true", "yes", "1"})
_FALSE_WORDS = frozenset({"false", "no", "0"})


class SchemaError(ValueError):
    """Raised when a schema, header or argument is malformed."""


@dataclass(frozen=True)
class ColumnSpec:
    """One column of a CSV schema.

    ``required`` columns must appear in the header and must not be empty in
    any row.  Optional columns may be absent from the header; when present,
    an empty cell is coerced to ``None``.
    """

    name: str
    kind: str = "str"
    required: bool = True

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name or self.name != self.name.strip():
            raise SchemaError("column name must be a non-empty string without surrounding whitespace")
        if type(self.kind) is not str or self.kind not in KINDS:
            raise SchemaError(f"unknown column kind {self.kind!r}; expected one of {KINDS}")
        if type(self.required) is not bool:
            raise SchemaError("column 'required' must be a bool")


@dataclass(frozen=True)
class RowError:
    """A validation problem for one data row.

    ``row_number`` is 1-based and counts data rows only (the header is not
    counted).  ``column`` is ``None`` for row-wide problems such as a wrong
    field count.
    """

    row_number: int
    column: Optional[str]
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating rows against a schema.

    ``valid_rows`` holds one dict per fully valid row, keyed by column name
    and in input order.  ``errors`` is sorted by ``(row_number, column order)``.
    """

    valid_rows: Tuple[dict, ...]
    errors: Tuple[RowError, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def _check_str_sequence(value: object, what: str) -> Tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise SchemaError(f"{what} must be a list or tuple of strings")
    for item in value:
        if type(item) is not str:
            raise SchemaError(f"{what} must contain only strings, got {type(item).__name__}")
    return tuple(value)


def _check_schema(schema: object) -> Tuple[ColumnSpec, ...]:
    if isinstance(schema, (str, bytes)) or not isinstance(schema, (list, tuple)):
        raise SchemaError("schema must be a list or tuple of ColumnSpec")
    if not schema:
        raise SchemaError("schema must contain at least one column")
    seen = set()
    for spec in schema:
        if type(spec) is not ColumnSpec:
            raise SchemaError("schema must contain only ColumnSpec items")
        if spec.name in seen:
            raise SchemaError(f"duplicate column in schema: {spec.name!r}")
        seen.add(spec.name)
    return tuple(schema)


def check_header(header: Sequence[str], schema: Sequence[ColumnSpec]) -> Tuple[str, ...]:
    """Check a header row against a schema.

    Returns the problems as messages in deterministic order: first duplicated
    header names (in header order), then missing required columns (in schema
    order).  An empty tuple means the header is acceptable.
    Raises :class:`SchemaError` for malformed arguments.
    """
    names = _check_str_sequence(header, "header")
    specs = _check_schema(schema)
    if not names:
        raise SchemaError("header must not be empty")
    problems = []
    counts: dict = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    reported = set()
    for name in names:
        if counts[name] > 1 and name not in reported:
            reported.add(name)
            problems.append(f"duplicate header column: {name!r}")
    present = set(names)
    for spec in specs:
        if spec.required and spec.name not in present:
            problems.append(f"missing required column: {spec.name!r}")
    return tuple(problems)


def coerce_value(text: object, kind: str) -> object:
    """Convert one cell string to ``kind``.

    - ``str``: returned unchanged.
    - ``int``: optional sign followed by ASCII digits, surrounding spaces ignored.
    - ``float``: a finite decimal number; ``nan`` and ``inf`` are rejected.
    - ``bool``: ``true/yes/1`` or ``false/no/0``, case-insensitive.

    Raises :class:`ValueError` when the text does not fit the kind, and
    :class:`SchemaError` when the arguments have the wrong type or kind.
    """
    if type(text) is not str:
        raise SchemaError("cell text must be a string")
    if type(kind) is not str or kind not in KINDS:
        raise SchemaError(f"unknown column kind {kind!r}; expected one of {KINDS}")
    if kind == "str":
        return text
    stripped = text.strip()
    if kind == "int":
        if not _INT_RE.match(stripped):
            raise ValueError(f"not an integer: {text!r}")
        try:
            return int(stripped)
        except ValueError:
            raise ValueError(f"not an integer: {text!r}") from None
    if kind == "float":
        try:
            number = float(stripped)
        except (ValueError, OverflowError):
            raise ValueError(f"not a number: {text!r}") from None
        if not math.isfinite(number):
            raise ValueError(f"not a finite number: {text!r}")
        return number
    lowered = stripped.lower()
    if lowered in _TRUE_WORDS:
        return True
    if lowered in _FALSE_WORDS:
        return False
    raise ValueError(f"not a boolean: {text!r}")


def validate_rows(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    schema: Sequence[ColumnSpec],
) -> ValidationReport:
    """Validate data rows against a header and schema.

    Each row must have exactly as many fields as the header.  Header problems
    from :func:`check_header` are raised as :class:`SchemaError`, since no row
    can be interpreted without a usable header.  Cell problems become
    :class:`RowError` entries.
    """
    names = _check_str_sequence(header, "header")
    specs = _check_schema(schema)
    if isinstance(rows, (str, bytes)) or not isinstance(rows, (list, tuple)):
        raise SchemaError("rows must be a list or tuple of rows")
    problems = check_header(names, specs)
    if problems:
        raise SchemaError("; ".join(problems))

    index_of = {name: i for i, name in enumerate(names)}
    order = {spec.name: n for n, spec in enumerate(specs)}
    checked = [spec for spec in specs if spec.name in index_of]
    checked.sort(key=lambda spec: index_of[spec.name])

    valid: list = []
    errors: list = []
    for row_number, row in enumerate(rows, start=1):
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise SchemaError(f"row {row_number} must be a list or tuple of strings")
        for cell in row:
            if type(cell) is not str:
                raise SchemaError(f"row {row_number} must contain only strings")
        if len(row) != len(names):
            errors.append(
                RowError(row_number, None, f"expected {len(names)} fields, got {len(row)}")
            )
            continue
        record: dict = {}
        row_errors: list = []
        for spec in checked:
            text = row[index_of[spec.name]]
            if text == "" and not spec.required:
                record[spec.name] = None
                continue
            if text == "":
                row_errors.append(RowError(row_number, spec.name, "required value is empty"))
                continue
            try:
                record[spec.name] = coerce_value(text, spec.kind)
            except ValueError as exc:
                row_errors.append(RowError(row_number, spec.name, str(exc)))
        if row_errors:
            row_errors.sort(key=lambda err: order[err.column])
            errors.extend(row_errors)
        else:
            ordered = {spec.name: record[spec.name] for spec in specs if spec.name in record}
            valid.append(ordered)
    return ValidationReport(valid_rows=tuple(valid), errors=tuple(errors))


def validate_csv_text(text: str, schema: Sequence[ColumnSpec]) -> ValidationReport:
    """Parse CSV text (first row is the header) and validate it.

    Completely blank lines are skipped and do not count as data rows.
    Raises :class:`SchemaError` for non-string input, text without a header,
    a header problem, or text that the ``csv`` module cannot parse.
    """
    if type(text) is not str:
        raise SchemaError("csv text must be a string")
    _check_schema(schema)
    try:
        records = [record for record in csv.reader(io.StringIO(text, newline=""), strict=True) if record]
    except csv.Error as exc:
        raise SchemaError(f"malformed csv: {exc}") from None
    if not records:
        raise SchemaError("csv text has no header row")
    header, rows = records[0], records[1:]
    return validate_rows(header, rows, schema)
