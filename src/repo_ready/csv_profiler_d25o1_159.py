"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV text and returns a JSON-serializable report:

* ``dialect`` - the delimiter and quote character (sniffed from the first
  lines among :data:`CANDIDATE_DELIMITERS`, falling back to a comma).
* ``columns`` - one entry per header column, in header order, with the
  inferred type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  null count and rate, distinct non-null value count and min/max bounds.
* ``anomalies`` - ragged rows, duplicate header names, high-null columns and
  type-drift cells, each tagged with exact 1-based physical line numbers.

The first non-blank record is the header; blank lines are skipped but still
counted for line numbers.  A record's line is the physical line it starts on,
so quoted fields spanning several lines are reported correctly.  Cells that
are missing from short rows count as nulls; extra cells are ignored.

A column's type is the most common type among its non-null values (``int``
values count towards ``float`` when the column also holds floats; ties go to
the earlier type in :data:`TYPE_ORDER`).  Non-null cells whose type does not
fit the column type are reported as type drift; ``string`` columns accept
anything.  Only the standard library is used.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = [
    "CANDIDATE_DELIMITERS",
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "NULL_TOKENS",
    "TYPE_ORDER",
    "classify_value",
    "profile_csv",
]

CANDIDATE_DELIMITERS = ",;\t|"
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
SNIFF_LINES = 50
_BOM = chr(0xFEFF)

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_TOKENS = frozenset({"true", "false", "yes", "no"})


def classify_value(value: str) -> str | None:
    """Return the type name of a stripped cell value, or ``None`` for nulls."""
    if value.lower() in NULL_TOKENS:
        return None
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in _BOOL_TOKENS:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _fits(value_type: str, column_type: str) -> bool:
    return (
        value_type == column_type
        or column_type == "string"
        or (value_type == "int" and column_type == "float")
    )


def _sniff_dialect(text: str) -> tuple[str, str]:
    sample = "\n".join(text.splitlines()[:SNIFF_LINES])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=CANDIDATE_DELIMITERS)
    except csv.Error:
        return ",", '"'
    return dialect.delimiter, dialect.quotechar or '"'


def _read_records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter, quotechar=quotechar)
    records = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row:
            records.append((start_line, [cell.strip() for cell in row]))
    return records


def _infer_column_type(types: Counter[str]) -> str:
    if not types:
        return "string"
    counts = dict(types)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    return max(TYPE_ORDER, key=lambda name: (counts.get(name, 0), -TYPE_ORDER.index(name)))


def _bounds(column_type: str, values: list[tuple[str, str]]) -> tuple[Any, Any]:
    fitting = [value for value, value_type in values if _fits(value_type, column_type)]
    if not fitting or column_type == "bool":
        return None, None
    if column_type == "int":
        numbers: list[Any] = [int(value) for value in fitting]
    elif column_type == "float":
        numbers = [float(value) for value in fitting]
    else:
        # ISO dates sort chronologically as strings; plain strings lexically.
        numbers = fitting
    return min(numbers), max(numbers)


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` overrides dialect sniffing.  Columns whose null rate is at
    least ``high_null_threshold`` are reported as high-null columns.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter, quotechar = _sniff_dialect(text)
    else:
        quotechar = '"'
    records = _read_records(text, delimiter, quotechar)

    anomalies: dict[str, list[dict[str, Any]]] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    report.update(header_line=header_line, row_count=len(rows), column_count=width)

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    for name, found in positions.items():
        if len(found) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "line": header_line, "positions": found}
            )

    cells: list[list[tuple[int, str, str]]] = [[] for _ in range(width)]
    null_counts = [0] * width
    for line, row in rows:
        if len(row) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(row)}
            )
        for index in range(width):
            value = row[index] if index < len(row) else ""
            value_type = classify_value(value)
            if value_type is None:
                null_counts[index] += 1
            else:
                cells[index].append((line, value, value_type))

    drift: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        column_cells = cells[index]
        column_type = _infer_column_type(Counter(t for _, _, t in column_cells))
        low, high = _bounds(column_type, [(value, t) for _, value, t in column_cells])
        null_rate = round(null_counts[index] / len(rows), 6) if rows else 0.0
        report["columns"].append(
            {
                "position": index + 1,
                "name": name,
                "type": column_type,
                "null_count": null_counts[index],
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in column_cells}),
                "min": low,
                "max": high,
            }
        )
        if rows and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"position": index + 1, "name": name, "null_rate": null_rate}
            )
        for line, value, value_type in column_cells:
            if not _fits(value_type, column_type):
                drift.append(
                    {
                        "line": line,
                        "position": index + 1,
                        "name": name,
                        "value": value,
                        "expected": column_type,
                        "actual": value_type,
                    }
                )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["position"]))
    return report
