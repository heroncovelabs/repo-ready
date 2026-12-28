"""CSV schema validation (variant d28c-003).

A :class:`CsvSchema` describes the expected columns of a CSV document: each
:class:`ColumnSpec` names a column, the type its values are coerced to
(``str``, ``int``, ``float`` or ``bool``), whether it is required, and optional
inclusive numeric bounds.  :func:`validate_csv` parses CSV text and
:func:`validate_rows` checks already-split records; both return a
:class:`ValidationReport` holding the coerced rows and every problem found.

Problems are reported as :class:`RowError` values rather than exceptions so
one run lists all of them.  Row numbers are 1-based and count the header as
row 1.  Errors are sorted by row, then by the column's position in the
schema (header-level problems for unknown columns sort last), then by code,
so the report is identical across runs.  Exceptions are raised only for
misuse of the API itself: ``TypeError`` for wrong argument types and
``ValueError`` for inconsistent schema definitions.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

TYPES = ("str", "int", "float", "bool")

_INT_RE = re.compile(r"^[+-]?\d+$")
_TRUE = frozenset({"true", "yes", "1"})
_FALSE = frozenset({"false", "no", "0"})

Value = str | int | float | bool | None


@dataclass(frozen=True)
class ColumnSpec:
    """Expected column: its name, value type, and constraints."""

    name: str
    type: str = "str"
    required: bool = True
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("column name must be a string")
        if not self.name.strip():
            raise ValueError("column name must not be empty")
        if self.type not in TYPES:
            raise ValueError(f"column {self.name!r} has unknown type; expected one of {TYPES}")
        if not isinstance(self.required, bool):
            raise TypeError(f"column {self.name!r} required flag must be a bool")
        for bound in (self.minimum, self.maximum):
            if bound is None:
                continue
            if isinstance(bound, bool) or not isinstance(bound, int | float):
                raise TypeError(f"column {self.name!r} bounds must be numbers")
            if not math.isfinite(bound):
                raise ValueError(f"column {self.name!r} bounds must be finite")
            if self.type not in ("int", "float"):
                raise ValueError(f"column {self.name!r} bounds require a numeric type")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(f"column {self.name!r} minimum exceeds maximum")


@dataclass(frozen=True)
class CsvSchema:
    """Ordered set of column specs; extra columns are rejected unless allowed."""

    columns: tuple[ColumnSpec, ...]
    allow_extra_columns: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.columns, tuple):
            raise TypeError("columns must be a tuple of ColumnSpec")
        if not self.columns:
            raise ValueError("schema must define at least one column")
        seen: set[str] = set()
        for spec in self.columns:
            if not isinstance(spec, ColumnSpec):
                raise TypeError("columns must be a tuple of ColumnSpec")
            if spec.name in seen:
                raise ValueError(f"duplicate column {spec.name!r} in schema")
            seen.add(spec.name)
        if not isinstance(self.allow_extra_columns, bool):
            raise TypeError("allow_extra_columns must be a bool")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.columns)


@dataclass(frozen=True, order=True)
class RowError:
    """One validation problem; ``row`` is 1-based with the header as row 1."""

    row: int
    column: str
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of validating a CSV document against a schema."""

    header: tuple[str, ...]
    rows: tuple[Mapping[str, Value], ...] = ()
    errors: tuple[RowError, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors


def coerce_value(raw: str, spec: ColumnSpec) -> Value:
    """Convert ``raw`` to ``spec.type`` after stripping surrounding whitespace.

    Empty values become ``None``.  Raises ``ValueError`` when the text is not
    a valid literal of the type or a numeric value falls outside the bounds.
    """
    if not isinstance(raw, str):
        raise TypeError("raw value must be a string")
    if not isinstance(spec, ColumnSpec):
        raise TypeError("spec must be a ColumnSpec")
    text = raw.strip()
    if not text:
        return None
    if spec.type == "str":
        return text
    if spec.type == "bool":
        lowered = text.lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        raise ValueError("expected a boolean (true/false, yes/no, 1/0)")
    number: int | float
    if spec.type == "int":
        if not _INT_RE.match(text):
            raise ValueError("expected an integer")
        number = int(text)
    else:
        try:
            number = float(text)
        except ValueError:
            raise ValueError("expected a number") from None
        if not math.isfinite(number):
            raise ValueError("expected a finite number")
    if spec.minimum is not None and number < spec.minimum:
        raise ValueError(f"value is below minimum {spec.minimum}")
    if spec.maximum is not None and number > spec.maximum:
        raise ValueError(f"value is above maximum {spec.maximum}")
    return number


def validate_header(header: Sequence[str], schema: CsvSchema) -> tuple[RowError, ...]:
    """Return header problems: blank, duplicate, missing, or unexpected columns."""
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    names = _as_header(header)
    errors: list[RowError] = []
    seen: set[str] = set()
    for index, name in enumerate(names, start=1):
        if not name:
            errors.append(RowError(1, "", "blank_column", f"header field {index} is blank"))
        elif name in seen:
            errors.append(RowError(1, name, "duplicate_column", f"column {name!r} appears more than once"))
        seen.add(name)
    for spec in schema.columns:
        if spec.required and spec.name not in seen:
            errors.append(RowError(1, spec.name, "missing_column", f"required column {spec.name!r} is missing"))
    if not schema.allow_extra_columns:
        known = set(schema.names)
        for name in names:
            if name and name not in known:
                errors.append(RowError(1, name, "unexpected_column", f"column {name!r} is not in the schema"))
    return _sorted(errors, schema)


def validate_rows(records: Iterable[Sequence[str]], schema: CsvSchema) -> ValidationReport:
    """Validate records whose first item is the header row.

    Data rows with a different field count than the header are reported as
    ``field_count`` and skipped; other rows are coerced column by column and
    only rows without errors appear in ``ValidationReport.rows``.
    """
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    if isinstance(records, str | bytes):
        raise TypeError("records must be an iterable of string sequences")
    iterator = iter(records)
    first = next(iterator, None)
    if first is None:
        return ValidationReport((), (), (RowError(0, "", "empty_input", "input has no header row"),))
    header = _as_header(first)
    errors = list(validate_header(header, schema))
    if any(error.code != "unexpected_column" for error in errors):
        # Column positions are unreliable, so data rows are not checked.
        return ValidationReport(header, (), _sorted(errors, schema))

    positions = {name: index for index, name in enumerate(header)}
    rows: list[Mapping[str, Value]] = []
    for row_number, record in enumerate(iterator, start=2):
        fields = _as_record(record, f"row {row_number}")
        if not any(value.strip() for value in fields):
            continue
        if len(fields) != len(header):
            errors.append(
                RowError(
                    row_number,
                    "",
                    "field_count",
                    f"expected {len(header)} fields, found {len(fields)}",
                )
            )
            continue
        row, row_errors = _coerce_row(fields, positions, schema, row_number)
        errors.extend(row_errors)
        if not row_errors:
            rows.append(row)
    return ValidationReport(header, tuple(rows), _sorted(errors, schema))


def validate_csv(text: str, schema: CsvSchema, *, delimiter: str = ",") -> ValidationReport:
    """Parse CSV ``text`` and validate it with :func:`validate_rows`."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(delimiter, str):
        raise TypeError("delimiter must be a string")
    if len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if delimiter in "\r\n\"":
        raise ValueError("delimiter must not be a quote or line break")
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    records: list[list[str]] = []
    try:
        for record in reader:
            records.append(record)
    except csv.Error as exc:
        report = validate_rows(records, schema) if records else ValidationReport(())
        malformed = RowError(reader.line_num, "", "malformed_csv", f"could not parse CSV: {exc}")
        return ValidationReport(report.header, report.rows, _sorted([*report.errors, malformed], schema))
    return validate_rows(records, schema)


def _coerce_row(
    fields: Sequence[str],
    positions: Mapping[str, int],
    schema: CsvSchema,
    row_number: int,
) -> tuple[dict[str, Value], list[RowError]]:
    row: dict[str, Value] = {}
    errors: list[RowError] = []
    for spec in schema.columns:
        if spec.name not in positions:
            row[spec.name] = None
            continue
        try:
            value = coerce_value(fields[positions[spec.name]], spec)
        except ValueError as exc:
            errors.append(RowError(row_number, spec.name, "invalid_value", str(exc)))
            continue
        if value is None and spec.required:
            errors.append(RowError(row_number, spec.name, "missing_value", "required value is empty"))
            continue
        row[spec.name] = value
    return row, errors


def _as_record(record: object, label: str) -> tuple[str, ...]:
    if isinstance(record, str | bytes) or not isinstance(record, Sequence):
        raise TypeError(f"{label} must be a sequence of strings")
    if not all(isinstance(item, str) for item in record):
        raise TypeError(f"{label} must contain only strings")
    return tuple(record)


def _as_header(record: object) -> tuple[str, ...]:
    return tuple(name.strip() for name in _as_record(record, "header"))


def _sorted(errors: Iterable[RowError], schema: CsvSchema) -> tuple[RowError, ...]:
    order = {name: index for index, name in enumerate(schema.names)}
    unknown = len(order)
    return tuple(
        sorted(
            errors,
            key=lambda error: (error.row, order.get(error.column, unknown), error.column, error.code, error.message),
        )
    )
