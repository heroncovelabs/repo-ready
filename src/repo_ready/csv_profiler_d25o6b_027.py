"""Deterministic CSV schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV text and returns a JSON-serializable report built
with the standard library ``csv`` module only.  The first non-blank record is
the header; blank lines are skipped.  Line numbers are 1-based physical line
numbers of the record's first line (a quoted field spanning several lines
keeps the line where its record starts).

Per column the report gives the inferred type (``int``, ``float``, ``bool``,
``iso_date`` or ``string``), null count and rate, distinct non-null value
count and min/max bounds.  The inferred type is the most common type among
the non-null cells; an ``int`` cell counts as ``float`` once the column holds
a float cell.  Ties go to the more general type.  Every other non-null cell is
reported as type drift with its line number, however short the column.

Anomalies: ragged rows (field count differs from the header), duplicate header
names, high-null columns (null rate above a threshold) and type-drift cells.
Columns keep header order; anomaly lists are sorted by line and column.
Nothing is raised for malformed content; it is reported instead.
"""

from __future__ import annotations

import csv
import datetime
import io
import json
import re
from collections import Counter
from typing import Any

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

TYPE_BOOL = "bool"
TYPE_INT = "int"
TYPE_FLOAT = "float"
TYPE_ISO_DATE = "iso_date"
TYPE_STRING = "string"

# Ordered from most specific to most general; ties resolve to the later entry.
_GENERALITY = (TYPE_BOOL, TYPE_INT, TYPE_FLOAT, TYPE_ISO_DATE, TYPE_STRING)

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
    """Return the type of a non-null, stripped cell value."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return TYPE_BOOL
    if _INT_RE.fullmatch(value):
        return TYPE_INT
    if _FLOAT_RE.fullmatch(value):
        return TYPE_FLOAT
    if _DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return TYPE_STRING
        return TYPE_ISO_DATE
    return TYPE_STRING


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    previous_line = 0
    for fields in reader:
        start = previous_line + 1
        previous_line = reader.line_num
        if not fields:  # blank line
            continue
        records.append((start, fields))
    return records


def _bounds(kind: str, values: list[str]) -> tuple[Any, Any]:
    if not values or kind == TYPE_BOOL:
        return None, None
    if kind == TYPE_INT:
        numbers = [int(v) for v in values]
        return min(numbers), max(numbers)
    if kind == TYPE_FLOAT:
        numbers = [float(v) for v in values]
        return min(numbers), max(numbers)
    # ISO dates and strings: ISO dates order lexically, as do the strings here.
    return min(values), max(values)


def _profile_column(
    name: str,
    index: int,
    cells: list[tuple[int, str | None]],
    row_count: int,
    high_null_threshold: float,
    drift: list[dict[str, Any]],
) -> dict[str, Any]:
    """Profile one column. ``cells`` holds ``(line, value_or_None)`` per data row."""
    present = [(line, value.strip()) for line, value in cells if value is not None]
    non_null = [(line, value) for line, value in present if value != ""]
    null_count = row_count - len(non_null)

    kinds = [(line, value, _classify(value)) for line, value in non_null]
    if any(kind == TYPE_FLOAT for _, _, kind in kinds):
        kinds = [
            (line, value, TYPE_FLOAT if kind == TYPE_INT else kind)
            for line, value, kind in kinds
        ]

    if kinds:
        counts = Counter(kind for _, _, kind in kinds)
        dominant = max(
            counts,
            key=lambda kind: (counts[kind], _GENERALITY.index(kind)),
        )
    else:
        dominant = TYPE_STRING

    for line, value, kind in kinds:
        if kind != dominant:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "column_index": index,
                    "value": value,
                    "expected_type": dominant,
                    "actual_type": kind,
                }
            )

    typed_values = [value for _, value, kind in kinds if kind == dominant]
    minimum, maximum = _bounds(dominant, typed_values)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    return {
        "index": index,
        "name": name,
        "type": dominant,
        "count": row_count,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in non_null}),
        "min": minimum,
        "max": maximum,
    }


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    Report keys: ``header_line``, ``row_count``, ``columns`` (header order),
    and ``anomalies`` with ``ragged_rows``, ``duplicate_headers``,
    ``high_null_columns`` and ``type_drift``.  Empty or blank input yields no
    columns and no rows.
    """
    if len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    records = _records(text, delimiter)
    if not records:
        return {
            "header_line": None,
            "row_count": 0,
            "columns": [],
            "anomalies": {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        }

    header_line, header = records[0]
    data = records[1:]
    width = len(header)

    ragged: list[dict[str, Any]] = []
    for line, fields in data:
        if len(fields) != width:
            ragged.append(
                {"line": line, "expected": width, "actual": len(fields)}
            )

    seen: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        seen.setdefault(name, []).append(index)
    duplicates = [
        {"name": name, "columns": indices}
        for name, indices in sorted(seen.items(), key=lambda item: item[1][0])
        if len(indices) > 1
    ]

    drift: list[dict[str, Any]] = []
    columns: list[dict[str, Any]] = []
    row_count = len(data)
    for index, name in enumerate(header):
        cells: list[tuple[int, str | None]] = []
        for line, fields in data:
            cells.append((line, fields[index] if index < len(fields) else None))
        columns.append(
            _profile_column(
                name, index, cells, row_count, high_null_threshold, drift
            )
        )

    high_null = [
        col["name"]
        for col in columns
        if row_count > 0 and col["null_rate"] > high_null_threshold
    ]
    drift.sort(key=lambda item: (item["line"], item["column_index"]))

    return {
        "header_line": header_line,
        "row_count": row_count,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }


def report_to_json(report: dict[str, Any]) -> str:
    """Serialize a report with sorted keys so equal reports give equal text."""
    return json.dumps(report, sort_keys=True, separators=(",", ":"))
