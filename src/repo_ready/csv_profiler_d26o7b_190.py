"""Deterministic CSV schema profiler and data-quality anomaly detector.

``profile_csv`` reads CSV *text* with the standard library :mod:`csv` module
only and returns a plain, JSON-serializable :class:`dict`:

- per-column inferred type (``int``, ``float``, ``bool``, ``iso_date`` or
  ``string``), null count/rate, distinct count, and min/max bounds;
- anomalies with exact 1-based physical line numbers: ragged rows, duplicate
  header names, high-null columns and type-drift cells.

Rules
-----
- A cell that is empty after stripping whitespace is null.
- A column's type is the most common type among its non-null cells.  An
  ``int`` cell counts as ``float`` once the column holds at least one
  ``float`` cell.  Ties go to the type that appears first in the column.
  A column with no non-null cells is reported as ``string``.
- Every other non-null cell whose type differs from the column type is
  type drift and is reported with its line.  There is no minimum share or
  minimum row count for this.
- Ragged rows (field count differs from the header) are reported and are
  excluded from column statistics, because their cells may be misaligned.
- Blank lines are ignored.  The first non-blank record is the header.
- Line numbers are physical lines, so a quoted field that spans several
  lines is reported at the line where its record starts.
"""

from __future__ import annotations

import csv
import datetime as _datetime
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv"]

COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")

_BOM = "\ufeff"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _label(value: str) -> str:
    """Return the type label of one stripped, non-empty cell value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            _datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _to_number(value: str, column_type: str) -> int | float:
    if column_type == "int":
        return int(value)
    return float(value)


def _bounds(
    conforming: list[str], column_type: str
) -> tuple[Any, Any]:
    """Return ``(min, max)`` of the conforming values of a column."""
    if not conforming or column_type == "bool":
        return None, None
    if column_type in ("int", "float"):
        numbers = [_to_number(v, column_type) for v in conforming]
        return min(numbers), max(numbers)
    # ISO dates (YYYY-MM-DD, validated) and strings order lexicographically.
    return min(conforming), max(conforming)


def _profile_column(
    index: int,
    name: str,
    good_rows: list[tuple[int, list[str]]],
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Profile one column.

    Returns ``(column_report, drift_entries, is_high_null)``.
    """
    cells = [(line, row[index].strip()) for line, row in good_rows]
    non_null = [(line, value) for line, value in cells if value != ""]
    null_count = len(cells) - len(non_null)
    null_rate = null_count / len(cells) if cells else 0.0

    labels = [_label(value) for _, value in non_null]
    has_float = "float" in labels
    effective = [
        "float" if (has_float and label == "int") else label
        for label in labels
    ]

    counts = Counter(effective)
    appearance: dict[str, int] = {}
    for label in effective:
        appearance.setdefault(label, len(appearance))
    if effective:
        column_type = max(
            appearance, key=lambda t: (counts[t], -appearance[t])
        )
    else:
        column_type = "string"

    drift: list[dict[str, Any]] = []
    conforming: list[str] = []
    for (line, value), label in zip(non_null, effective):
        if label == column_type:
            conforming.append(value)
        else:
            drift.append(
                {
                    "line": line,
                    "column_index": index,
                    "column": name,
                    "value": value,
                    "expected_type": column_type,
                    "actual_type": label,
                }
            )

    low, high = _bounds(conforming, column_type)
    distinct_count = len({value for _, value in non_null})
    is_high_null = bool(cells) and null_rate >= high_null_threshold

    report = {
        "index": index,
        "name": name,
        "type": column_type,
        "type_counts": {label: counts[label] for label in sorted(counts)},
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": distinct_count,
        "min": low,
        "max": high,
    }
    return report, drift, is_high_null


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic report.

    Args:
        text: The CSV document.  The first non-blank record is the header.
        delimiter: Field delimiter passed to :func:`csv.reader`.
        high_null_threshold: A column is high-null when its null rate is at
            least this value (``0 < value <= 1``).  Columns with no data rows
            are never high-null.

    Raises:
        ValueError: If ``high_null_threshold`` is outside ``(0, 1]``.
    """
    if not 0 < high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be in (0, 1]")

    if text.startswith(_BOM):
        text = text[len(_BOM):]

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if not row:
            continue
        records.append((start_line, row))

    if not records:
        return {
            "delimiter": delimiter,
            "rows": 0,
            "well_formed_rows": 0,
            "columns": [],
            "anomalies": {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        }

    header_line, header_row = records[0]
    names = [field.strip() for field in header_row]
    data = records[1:]
    width = len(names)

    ragged: list[dict[str, Any]] = []
    good_rows: list[tuple[int, list[str]]] = []
    for line, row in data:
        if len(row) != width:
            ragged.append(
                {"line": line, "expected": width, "actual": len(row)}
            )
        else:
            good_rows.append((line, row))

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "columns": indices, "line": header_line}
        for name, indices in positions.items()
        if len(indices) > 1
    ]

    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        report, drift, is_high_null = _profile_column(
            index, name, good_rows, high_null_threshold
        )
        columns.append(report)
        type_drift.extend(drift)
        if is_high_null:
            high_null.append(
                {
                    "index": index,
                    "name": name,
                    "null_rate": report["null_rate"],
                }
            )

    type_drift.sort(key=lambda d: (d["line"], d["column_index"]))

    return {
        "delimiter": delimiter,
        "rows": len(data),
        "well_formed_rows": len(good_rows),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null,
            "type_drift": type_drift,
        },
    }
