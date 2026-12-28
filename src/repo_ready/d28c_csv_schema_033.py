"""Validate CSV header rows, required columns, type coercions and row errors.

Variant ``d28c-033`` of the CSV schema utility.

Inputs
------
:class:`ColumnSpec` describes one column: its name, its type (one of
:data:`TYPE_NAMES`), whether it must appear in the header (``required``) and
whether an empty cell is acceptable (``nullable``).  :class:`CsvSchema` is an
ordered tuple of column specs plus ``allow_extra_columns``.

Model
-----
:func:`validate_header` checks a header row against a schema: duplicate,
empty and unexpected column names, and missing required columns.

:func:`coerce_value` converts one raw cell to the declared type:

* ``str``   - kept verbatim;
* ``int``   - optional sign and decimal digits, surrounding whitespace ignored;
* ``float`` - finite decimal number (``nan`` and ``inf`` are rejected);
* ``bool``  - case-insensitive ``true``/``false``/``yes``/``no``/``1``/``0``.

:func:`validate_csv_text` parses a whole CSV document.  Problems in the data
are *reported*, not raised: each one becomes a :class:`RowError`.  Errors are
sorted by ``(line, column, message)`` so the output is deterministic.  Only
misuse of the API (wrong argument types or an invalid schema) raises
:class:`CsvSchemaError`.

Only the Python standard library is used.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

__all__ = [
    "TYPE_NAMES",
    "ColumnSpec",
    "CsvSchema",
    "CsvSchemaError",
    "CsvValidationReport",
    "RowError",
    "coerce_value",
    "validate_csv_text",
    "validate_header",
]

TYPE_NAMES: Final[frozenset[str]] = frozenset({"str", "int", "float", "bool"})

_INT_RE: Final = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE: Final = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_TRUE_WORDS: Final[frozenset[str]] = frozenset({"true", "yes", "1"})
_FALSE_WORDS: Final[frozenset[str]] = frozenset({"false", "no", "0"})


class CsvSchemaError(ValueError):
    """Raised for invalid API arguments (wrong types or an invalid schema)."""


@dataclass(frozen=True, slots=True)
class RowError:
    """One problem found in a CSV document.

    ``line`` is the 1-based physical line number where the problem starts.
    ``column`` is the column name, or ``None`` for whole-row / header problems.
    """

    line: int
    column: str | None
    message: str


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    """Declaration of one CSV column."""

    name: str
    type: str = "str"
    required: bool = True
    nullable: bool = False

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name or self.name != self.name.strip():
            raise CsvSchemaError("column name must be a non-empty str without outer whitespace")
        if type(self.type) is not str or self.type not in TYPE_NAMES:
            raise CsvSchemaError(f"column type must be one of {sorted(TYPE_NAMES)}")
        if type(self.required) is not bool:
            raise CsvSchemaError("required must be a bool")
        if type(self.nullable) is not bool:
            raise CsvSchemaError("nullable must be a bool")


@dataclass(frozen=True, slots=True)
class CsvSchema:
    """Ordered column declarations; column names must be unique."""

    columns: tuple[ColumnSpec, ...] = field(default=())
    allow_extra_columns: bool = False

    def __post_init__(self) -> None:
        if type(self.columns) is not tuple:
            raise CsvSchemaError("columns must be a tuple of ColumnSpec")
        if not self.columns:
            raise CsvSchemaError("columns must not be empty")
        seen: set[str] = set()
        for spec in self.columns:
            if type(spec) is not ColumnSpec:
                raise CsvSchemaError("columns must contain only ColumnSpec instances")
            if spec.name in seen:
                raise CsvSchemaError(f"duplicate column name in schema: {spec.name!r}")
            seen.add(spec.name)
        if type(self.allow_extra_columns) is not bool:
            raise CsvSchemaError("allow_extra_columns must be a bool")


@dataclass(frozen=True, slots=True)
class CsvValidationReport:
    """Result of :func:`validate_csv_text`.

    ``rows`` holds only fully valid data rows, as ``(line, values)`` pairs in
    document order, where ``values`` maps each schema column name to its
    coerced value (in schema order).  ``errors`` holds every problem found.
    """

    rows: tuple[tuple[int, Mapping[str, object]], ...]
    errors: tuple[RowError, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def _check_schema(schema: object) -> CsvSchema:
    if type(schema) is not CsvSchema:
        raise CsvSchemaError("schema must be a CsvSchema instance")
    return schema


def _check_str_sequence(header: object) -> tuple[str, ...]:
    if not isinstance(header, Sequence) or isinstance(header, (str, bytes)):
        raise CsvSchemaError("header must be a sequence of str")
    cells: list[str] = []
    for cell in header:
        if type(cell) is not str:
            raise CsvSchemaError("header cells must be str")
        cells.append(cell)
    return tuple(cells)


_MAX_SHOWN: Final = 40


def _show(raw: str) -> str:
    """Return ``raw`` as a bounded repr for use in error messages."""
    if len(raw) > _MAX_SHOWN:
        return repr(raw[:_MAX_SHOWN] + "...")
    return repr(raw)


def _sort_key(error: RowError) -> tuple[int, str, str]:
    return (error.line, error.column or "", error.message)


def validate_header(header: Sequence[str], schema: CsvSchema) -> tuple[RowError, ...]:
    """Check a header row against ``schema``.

    Returns the problems as :class:`RowError` objects with ``line=1``, sorted
    deterministically.  An empty tuple means the header is acceptable.
    """
    cells = _check_str_sequence(header)
    schema = _check_schema(schema)
    return _header_errors(cells, schema, line=1)


def _header_errors(cells: tuple[str, ...], schema: CsvSchema, line: int) -> tuple[RowError, ...]:
    errors: list[RowError] = []
    known = {spec.name for spec in schema.columns}
    counts: dict[str, int] = {}
    for cell in cells:
        if cell == "" or cell != cell.strip():
            errors.append(RowError(line, None, "empty or padded column name in header"))
            continue
        counts[cell] = counts.get(cell, 0) + 1
    for name, count in counts.items():
        if count > 1:
            errors.append(RowError(line, name, "duplicate column in header"))
        if name not in known and not schema.allow_extra_columns:
            errors.append(RowError(line, name, "unexpected column"))
    present = set(counts)
    for spec in schema.columns:
        if spec.required and spec.name not in present:
            errors.append(RowError(line, spec.name, "required column missing"))
    return tuple(sorted(errors, key=_sort_key))


def coerce_value(raw: str, type_name: str, *, nullable: bool = False) -> object | None:
    """Convert one raw CSV cell to ``type_name``.

    An empty (or whitespace-only, for non-``str`` types) cell yields ``None``
    when ``nullable`` is true and raises :class:`CsvSchemaError` otherwise.
    Invalid values also raise :class:`CsvSchemaError`.
    """
    if type(raw) is not str:
        raise CsvSchemaError("raw value must be str")
    if type(type_name) is not str or type_name not in TYPE_NAMES:
        raise CsvSchemaError(f"type must be one of {sorted(TYPE_NAMES)}")
    if type(nullable) is not bool:
        raise CsvSchemaError("nullable must be a bool")

    if type_name == "str":
        if raw == "":
            if nullable:
                return None
            raise CsvSchemaError("empty value")
        return raw

    text = raw.strip()
    if text == "":
        if nullable:
            return None
        raise CsvSchemaError("empty value")

    if type_name == "int":
        if not _INT_RE.fullmatch(text):
            raise CsvSchemaError(f"invalid int: {_show(raw)}")
        try:
            return int(text)
        except ValueError as exc:  # e.g. digit count above the int parser limit
            raise CsvSchemaError(f"invalid int: {_show(raw)}") from exc

    if type_name == "float":
        if not _FLOAT_RE.fullmatch(text):
            raise CsvSchemaError(f"invalid float: {_show(raw)}")
        try:
            value = float(text)
        except (ValueError, OverflowError) as exc:
            raise CsvSchemaError(f"invalid float: {_show(raw)}") from exc
        if not math.isfinite(value):
            raise CsvSchemaError(f"float out of range: {_show(raw)}")
        return value

    lowered = text.lower()
    if lowered in _TRUE_WORDS:
        return True
    if lowered in _FALSE_WORDS:
        return False
    raise CsvSchemaError(f"invalid bool: {_show(raw)}")


def validate_csv_text(text: str, schema: CsvSchema) -> CsvValidationReport:
    """Parse and validate a whole CSV document held in ``text``.

    The first non-blank record is the header.  Blank physical lines are
    skipped.  Every data record must have exactly as many fields as the
    header.  Cells of schema columns are coerced; a failing cell is reported
    once per cell and its row is left out of ``rows``.  A malformed CSV
    syntax error stops parsing and is reported at the line where it occurred.
    """
    if type(text) is not str:
        raise CsvSchemaError("text must be str")
    schema = _check_schema(schema)

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    errors: list[RowError] = []
    rows: list[tuple[int, Mapping[str, object]]] = []
    header: tuple[str, ...] | None = None
    index: dict[str, int] = {}

    while True:
        try:
            record = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            errors.append(RowError(reader.line_num, None, f"malformed CSV: {exc}"))
            break
        line = reader.line_num
        if not record:
            continue
        if header is None:
            header = tuple(record)
            header_errors = _header_errors(header, schema, line=line)
            errors.extend(header_errors)
            for position, name in enumerate(header):
                index.setdefault(name, position)
            continue
        if len(record) != len(header):
            errors.append(
                RowError(
                    line,
                    None,
                    f"expected {len(header)} fields, found {len(record)}",
                )
            )
            continue
        values: dict[str, object] = {}
        row_ok = True
        for spec in schema.columns:
            position = index.get(spec.name)
            if position is None:
                continue
            try:
                values[spec.name] = coerce_value(
                    record[position], spec.type, nullable=spec.nullable
                )
            except CsvSchemaError as exc:
                row_ok = False
                errors.append(RowError(line, spec.name, str(exc)))
        if row_ok:
            rows.append((line, values))

    if header is None:
        errors.append(RowError(1, None, "missing header row"))

    return CsvValidationReport(
        rows=tuple(rows),
        errors=tuple(sorted(errors, key=_sort_key)),
    )
