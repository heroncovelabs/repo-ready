"""Validate CSV header rows, required columns, cell types and row-level errors.

``validate_csv_text(text, schema)`` parses CSV text against a :class:`CsvSchema`
and returns a :class:`CsvValidationReport` with the accepted rows (already
coerced to Python values) and one :class:`RowError` per problem found.
``validate_header(header, schema)`` checks only the header row and
``coerce_value(raw, column_type)`` converts a single cell.

Supported column types are ``"str"``, ``"int"``, ``"float"`` and ``"bool"``.
Cells are whitespace-stripped before coercion. An empty cell is ``None`` for an
optional column and an error for a required column. Booleans accept
``true/false``, ``yes/no`` and ``1/0`` (case-insensitive). Floats must be finite.

Blank lines are skipped. Line numbers are physical 1-based line numbers where a
record ends (the header is line 1). Errors are sorted by ``(line, column)`` so
output is deterministic. Only the Python standard library is used.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "COLUMN_TYPES",
    "ColumnSpec",
    "CsvSchema",
    "CsvValidationReport",
    "RowError",
    "coerce_value",
    "validate_csv_text",
    "validate_header",
]

COLUMN_TYPES: frozenset[str] = frozenset({"str", "int", "float", "bool"})

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_TRUE_WORDS = frozenset({"true", "yes", "1"})
_FALSE_WORDS = frozenset({"false", "no", "0"})


@dataclass(frozen=True)
class ColumnSpec:
    """One expected column: its header ``name``, ``type`` and whether it is ``required``."""

    name: str
    type: str = "str"
    required: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("column name must be a string")
        if not self.name or self.name != self.name.strip():
            raise ValueError("column name must be non-empty without surrounding whitespace")
        _check_type_name(self.type)
        if not isinstance(self.required, bool):
            raise TypeError("required must be a bool")


@dataclass(frozen=True)
class CsvSchema:
    """The expected columns. Extra header columns are rejected unless ``allow_extra_columns``."""

    columns: tuple[ColumnSpec, ...]
    allow_extra_columns: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.columns, (tuple, list)):
            raise TypeError("columns must be a tuple or list of ColumnSpec")
        if not self.columns:
            raise ValueError("schema must declare at least one column")
        for column in self.columns:
            if not isinstance(column, ColumnSpec):
                raise TypeError("every column must be a ColumnSpec")
        names = [column.name for column in self.columns]
        if len(set(names)) != len(names):
            raise ValueError("schema column names must be unique")
        if not isinstance(self.allow_extra_columns, bool):
            raise TypeError("allow_extra_columns must be a bool")
        object.__setattr__(self, "columns", tuple(self.columns))


@dataclass(frozen=True)
class RowError:
    """A problem in one CSV line. ``column`` is None for record-level problems."""

    line: int
    column: str | None
    message: str


@dataclass(frozen=True)
class CsvValidationReport:
    """Result of validating CSV text. ``rows`` holds only fully valid records."""

    header_errors: tuple[str, ...]
    row_errors: tuple[RowError, ...]
    rows: tuple[dict[str, object], ...]

    @property
    def ok(self) -> bool:
        return not self.header_errors and not self.row_errors


def _check_header_names(header: object) -> list[str]:
    if isinstance(header, (str, bytes)) or not isinstance(header, (list, tuple)):
        raise TypeError("header must be a list or tuple of strings")
    for name in header:
        if not isinstance(name, str):
            raise TypeError("header names must be strings")
    return list(header)


def _check_type_name(column_type: object) -> None:
    if not isinstance(column_type, str):
        raise TypeError("column type must be a string")
    if column_type not in COLUMN_TYPES:
        raise ValueError(f"column type must be one of {sorted(COLUMN_TYPES)}")


def _check_schema(schema: object) -> CsvSchema:
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    return schema


def validate_header(header: Sequence[str], schema: CsvSchema) -> tuple[str, ...]:
    """Return sorted header problems: blank, duplicate, missing or unexpected names.

    An empty result means the header matches the schema. Names are compared after
    stripping surrounding whitespace.
    """
    names = [name.strip() for name in _check_header_names(header)]
    schema = _check_schema(schema)
    errors: list[str] = []
    if not names:
        return ("header row is empty",)
    if any(not name for name in names):
        errors.append("header contains a blank column name")
    seen: set[str] = set()
    for name in names:
        if name and name in seen:
            errors.append(f"duplicate column {name!r}")
        seen.add(name)
    known = {column.name for column in schema.columns}
    for column in schema.columns:
        if column.required and column.name not in seen:
            errors.append(f"missing required column {column.name!r}")
    if not schema.allow_extra_columns:
        for name in sorted({n for n in names if n and n not in known}):
            errors.append(f"unexpected column {name!r}")
    return tuple(sorted(errors))


def coerce_value(raw: str, column_type: str) -> object:
    """Convert one cell to the Python value for ``column_type``.

    Raises ``ValueError`` when the text does not fit the type, and ``TypeError``
    when ``raw`` is not a string.
    """
    if not isinstance(raw, str):
        raise TypeError("raw value must be a string")
    _check_type_name(column_type)
    text = raw.strip()
    if column_type == "str":
        return text
    if column_type == "int":
        if not _INT_RE.fullmatch(text):
            raise ValueError(f"{raw!r} is not an integer")
        try:
            return int(text)
        except ValueError as exc:  # too many digits for Python's int limit
            raise ValueError(f"{raw!r} is not a supported integer") from exc
    if column_type == "float":
        if not _FLOAT_RE.fullmatch(text):
            raise ValueError(f"{raw!r} is not a number")
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"{raw!r} is not a finite number")
        return value
    lowered = text.lower()
    if lowered in _TRUE_WORDS:
        return True
    if lowered in _FALSE_WORDS:
        return False
    raise ValueError(f"{raw!r} is not a boolean")


def validate_csv_text(text: str, schema: CsvSchema) -> CsvValidationReport:
    """Validate CSV ``text`` (header row first) against ``schema``.

    Returns a report instead of raising for bad data. Raises ``TypeError`` for
    wrong argument types. Rows with the wrong field count or any bad cell are
    reported and left out of ``rows``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    schema = _check_schema(schema)

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        header = next(reader)
    except StopIteration:
        return CsvValidationReport(("header row is missing",), (), ())
    except csv.Error as exc:
        return CsvValidationReport((f"header row is malformed: {exc}",), (), ())
    header_errors = validate_header(header, schema)
    if header_errors:
        return CsvValidationReport(header_errors, (), ())

    names = [name.strip() for name in header]
    index_of = {name: index for index, name in enumerate(names)}
    row_errors: list[RowError] = []
    rows: list[dict[str, object]] = []
    while True:
        try:
            fields = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            row_errors.append(RowError(reader.line_num, None, f"malformed record: {exc}"))
            continue
        line = reader.line_num
        if not fields:
            continue
        if len(fields) != len(names):
            row_errors.append(
                RowError(line, None, f"expected {len(names)} fields, got {len(fields)}")
            )
            continue
        record: dict[str, object] = {}
        bad = False
        for column in schema.columns:
            if column.name not in index_of:  # optional column absent from the header
                record[column.name] = None
                continue
            raw = fields[index_of[column.name]]
            if not raw.strip():
                if column.required:
                    row_errors.append(RowError(line, column.name, "required value is empty"))
                    bad = True
                else:
                    record[column.name] = None
                continue
            try:
                record[column.name] = coerce_value(raw, column.type)
            except ValueError as exc:
                row_errors.append(RowError(line, column.name, str(exc)))
                bad = True
        if not bad:
            rows.append(record)

    row_errors.sort(key=lambda error: (error.line, error.column or ""))
    return CsvValidationReport((), tuple(row_errors), tuple(rows))
