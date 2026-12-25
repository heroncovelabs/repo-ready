"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV text and uses only the stdlib :mod:`csv` module. It
reports:

* the dialect (delimiter and quote character), chosen from a fixed candidate
  list using the header record, or taken from an explicit ``delimiter``;
* per column: the inferred type (``int``, ``float``, ``bool``, ``iso_date`` or
  ``string``), null count and rate, distinct count and min/max bounds;
* anomalies: ragged rows, duplicate header names, high-null columns and
  type-drift cells, with exact 1-based physical line numbers.

Type inference
--------------
A cell is *null* when it is empty or whitespace only. Every other cell is
classified once as ``bool`` (``true``/``false``, any case), ``int``, ``float``
(finite decimal notation), ``iso_date`` (``YYYY-MM-DD`` that is a real date)
or ``string``. The column type is the most common type among its non-null
cells; once a column holds a float, its int cells count as float. Ties go to
the more general type, in the order string > float > int > iso_date > bool.
Every other non-null cell is type drift and is reported with its line, however
short the column is. A column without non-null cells is typed ``string``.

Ragged rows are records whose field count differs from the header. Missing
fields count as nulls; extra fields are ignored for profiling. Blank lines are
not records and are skipped.

Output is a pure function of the input text and parameters, and
:meth:`CsvProfile.to_dict` returns plain JSON-serializable data with columns in
header order.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")

# Tie-break order: earlier wins when two types have the same weight.
_TIE_PRIORITY = {"string": 0, "float": 1, "int": 2, "iso_date": 3, "bool": 4}

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


@dataclass(frozen=True)
class Dialect:
    delimiter: str
    quotechar: str = '"'


@dataclass(frozen=True)
class ColumnProfile:
    index: int  # 1-based position in the header
    name: str
    inferred_type: str
    null_count: int
    non_null_count: int
    null_rate: float
    distinct_count: int
    min: Any
    max: Any


@dataclass(frozen=True)
class RaggedRow:
    line: int
    expected_fields: int
    found_fields: int


@dataclass(frozen=True)
class DuplicateHeader:
    name: str
    columns: tuple[int, ...]  # 1-based column positions


@dataclass(frozen=True)
class TypeDrift:
    line: int
    column: int  # 1-based column position
    name: str
    expected_type: str
    found_type: str


@dataclass(frozen=True)
class CsvProfile:
    dialect: Dialect
    row_count: int
    columns: tuple[ColumnProfile, ...]
    ragged_rows: tuple[RaggedRow, ...]
    duplicate_headers: tuple[DuplicateHeader, ...]
    high_null_columns: tuple[str, ...]
    type_drift: tuple[TypeDrift, ...]
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD

    def to_dict(self) -> dict[str, Any]:
        return {
            "dialect": {"delimiter": self.dialect.delimiter, "quotechar": self.dialect.quotechar},
            "row_count": self.row_count,
            "high_null_threshold": self.high_null_threshold,
            "columns": [
                {
                    "index": c.index,
                    "name": c.name,
                    "inferred_type": c.inferred_type,
                    "null_count": c.null_count,
                    "non_null_count": c.non_null_count,
                    "null_rate": c.null_rate,
                    "distinct_count": c.distinct_count,
                    "min": c.min,
                    "max": c.max,
                }
                for c in self.columns
            ],
            "anomalies": {
                "ragged_rows": [
                    {
                        "line": r.line,
                        "expected_fields": r.expected_fields,
                        "found_fields": r.found_fields,
                    }
                    for r in self.ragged_rows
                ],
                "duplicate_headers": [
                    {"name": d.name, "columns": list(d.columns)} for d in self.duplicate_headers
                ],
                "high_null_columns": list(self.high_null_columns),
                "type_drift": [
                    {
                        "line": t.line,
                        "column": t.column,
                        "name": t.name,
                        "expected_type": t.expected_type,
                        "found_type": t.found_type,
                    }
                    for t in self.type_drift
                ],
            },
        }


def _sniff_dialect(text: str, delimiter: str | None) -> Dialect:
    if delimiter is not None:
        if len(delimiter) != 1 or delimiter in ('"', "\r", "\n"):
            raise ValueError("delimiter must be a single character other than quote or newline")
        return Dialect(delimiter=delimiter)
    first_line = next((ln for ln in io.StringIO(text) if ln.strip()), "")
    best, best_fields = ",", 1
    for candidate in DELIMITER_CANDIDATES:
        try:
            header = next(csv.reader([first_line], delimiter=candidate), [])
        except csv.Error:
            continue
        if len(header) > best_fields:
            best, best_fields = candidate, len(header)
    return Dialect(delimiter=best)


def _classify(value: str) -> str:
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        try:
            if math.isfinite(float(value)):
                return "float"
        except ValueError:  # pragma: no cover - regex guarantees parsable text
            pass
        return "string"
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
            return "iso_date"
        except ValueError:
            return "string"
    return "string"


def _decide_type(type_counts: Counter) -> str:
    counts = Counter(type_counts)
    if counts.get("float"):
        counts["float"] += counts.pop("int", 0)
    candidates = [(t, n) for t, n in counts.items() if n > 0]
    if not candidates:
        return "string"
    candidates.sort(key=lambda item: (-item[1], _TIE_PRIORITY[item[0]]))
    return candidates[0][0]


def _compatible(found: str, decided: str) -> bool:
    return found == decided or (decided == "float" and found == "int")


def _bounds(values: list[str], decided: str) -> tuple[Any, Any]:
    if not values:
        return None, None
    if decided == "int":
        nums = [int(v) for v in values]
        return min(nums), max(nums)
    if decided == "float":
        nums = [float(v) for v in values]
        return min(nums), max(nums)
    if decided in ("iso_date", "string"):
        return min(values), max(values)
    return None, None  # bool has no meaningful bounds


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> CsvProfile:
    """Profile CSV ``text``; see the module docstring for the rules applied."""
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise ValueError("high_null_threshold must be a number between 0 and 1")
    if not (0.0 <= float(high_null_threshold) <= 1.0):
        raise ValueError("high_null_threshold must be a number between 0 and 1")

    dialect = _sniff_dialect(text, delimiter)
    reader = csv.reader(io.StringIO(text), delimiter=dialect.delimiter, quotechar=dialect.quotechar)

    header: list[str] | None = None
    records: list[tuple[int, list[str]]] = []  # (1-based start line, fields)
    last_line = 0
    try:
        for fields in reader:
            start = last_line + 1
            last_line = reader.line_num
            if not fields:  # blank line
                continue
            if header is None:
                header = fields
                continue
            records.append((start, fields))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV near line {last_line + 1}: {exc}") from None

    if header is None:
        header = []

    width = len(header)
    ragged = tuple(
        RaggedRow(line=line, expected_fields=width, found_fields=len(fields))
        for line, fields in records
        if len(fields) != width
    )

    name_positions: dict[str, list[int]] = {}
    for pos, name in enumerate(header, start=1):
        name_positions.setdefault(name, []).append(pos)
    duplicates = tuple(
        DuplicateHeader(name=name, columns=tuple(pos))
        for name, pos in sorted(name_positions.items())
        if len(pos) > 1
    )

    row_count = len(records)
    columns: list[ColumnProfile] = []
    drift: list[TypeDrift] = []
    high_null: list[str] = []

    for col_idx, name in enumerate(header):
        position = col_idx + 1
        cells: list[tuple[int, str | None]] = []
        for line, fields in records:
            if col_idx < len(fields) and fields[col_idx].strip():
                cells.append((line, fields[col_idx].strip()))
            else:
                cells.append((line, None))

        non_null = [(line, value) for line, value in cells if value is not None]
        types = [(line, value, _classify(value)) for line, value in non_null]
        decided = _decide_type(Counter(t for _, _, t in types))

        conforming: list[str] = []
        for line, value, found in types:
            if _compatible(found, decided):
                conforming.append(value)
            else:
                drift.append(
                    TypeDrift(
                        line=line,
                        column=position,
                        name=name,
                        expected_type=decided,
                        found_type=found,
                    )
                )

        null_count = row_count - len(non_null)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        if row_count and null_count / row_count > high_null_threshold:
            high_null.append(name)

        low, high = _bounds(conforming, decided)
        columns.append(
            ColumnProfile(
                index=position,
                name=name,
                inferred_type=decided,
                null_count=null_count,
                non_null_count=len(non_null),
                null_rate=null_rate,
                distinct_count=len({value for _, value in non_null}),
                min=low,
                max=high,
            )
        )

    return CsvProfile(
        dialect=dialect,
        row_count=row_count,
        columns=tuple(columns),
        ragged_rows=ragged,
        duplicate_headers=duplicates,
        high_null_columns=tuple(high_null),
        type_drift=tuple(drift),
        high_null_threshold=float(high_null_threshold),
    )


__all__ = [
    "COLUMN_TYPES",
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "ColumnProfile",
    "CsvProfile",
    "Dialect",
    "DuplicateHeader",
    "RaggedRow",
    "TypeDrift",
    "profile_csv",
]
