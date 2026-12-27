"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib ``csv`` module and returns a
JSON-serializable report:

- ``dialect``: the delimiter (detected from the header line unless given);
- ``columns``: one profile per header cell, in column order, with the inferred
  type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null rate,
  distinct count and min/max bounds;
- ``anomalies``: duplicate header names, ragged rows, type-drift cells and
  high-null columns, each carrying exact 1-based physical line numbers.

A column's type is its most common non-null value type, with ``int`` values
counted as ``float`` when the column also holds floats.  Ties are broken by
``TYPE_ORDER``.  Every non-null cell of another type is reported as type drift,
and min/max bounds are computed over the cells that match the column type.
"""

from __future__ import annotations

import csv
import io
import math
import re
from datetime import date
from typing import Any

INT = "int"
FLOAT = "float"
BOOL = "bool"
ISO_DATE = "iso_date"
STRING = "string"

TYPE_ORDER: tuple[str, ...] = (INT, FLOAT, BOOL, ISO_DATE, STRING)

DUPLICATE_HEADER = "duplicate_header"
RAGGED_ROW = "ragged_row"
TYPE_DRIFT = "type_drift"
HIGH_NULL = "high_null"

ANOMALY_ORDER: tuple[str, ...] = (DUPLICATE_HEADER, RAGGED_ROW, TYPE_DRIFT, HIGH_NULL)

CANDIDATE_DELIMITERS: tuple[str, ...] = (",", ";", "\t", "|")
BYTE_ORDER_MARK = chr(0xFEFF)
DEFAULT_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
BOOL_TOKENS = {"true": True, "false": False, "yes": True, "no": False}

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def is_null(value: str) -> bool:
    """Return True when a stripped cell value counts as missing."""
    return value.lower() in NULL_TOKENS


def infer_value_type(value: str) -> str:
    """Classify one non-null, stripped cell value."""
    if value.lower() in BOOL_TOKENS:
        return BOOL
    if _INT_RE.fullmatch(value):
        return INT
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return FLOAT
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return STRING
        return ISO_DATE
    return STRING


def detect_delimiter(header_line: str) -> str:
    """Pick the candidate delimiter occurring most often in the header line."""
    best = CANDIDATE_DELIMITERS[0]
    best_count = 0
    for candidate in CANDIDATE_DELIMITERS:
        count = header_line.count(candidate)
        if count > best_count:
            best, best_count = candidate, count
    return best


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every record that is not a blank line."""
    reader = csv.reader(io.StringIO(text, newline=None), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if len(row) > 1 or (row and row[0].strip()):
            records.append((start_line, [cell.strip() for cell in row]))
    return records


def _column_type(type_counts: dict[str, int]) -> str:
    counts = dict(type_counts)
    if counts.get(INT) and counts.get(FLOAT):
        counts[FLOAT] += counts.pop(INT)
    if not counts:
        return STRING
    return max(TYPE_ORDER, key=lambda name: (counts.get(name, 0), -TYPE_ORDER.index(name)))


def _matches(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type == INT and column_type == FLOAT)


def _typed(value: str, column_type: str) -> Any:
    if column_type == INT:
        return int(value)
    if column_type == FLOAT:
        return float(value)
    if column_type == BOOL:
        return BOOL_TOKENS[value.lower()]
    return value


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank record is the header.

    Columns whose null rate is at least ``null_threshold`` are flagged as
    high-null.  Cells missing from short rows count as nulls; extra cells in
    long rows are ignored by the column profiles.
    """
    text = text.removeprefix(BYTE_ORDER_MARK)
    if delimiter is None:
        first_line = next((line for line in text.splitlines() if line.strip()), "")
        delimiter = detect_delimiter(first_line)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    anomalies: list[dict[str, Any]] = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies.append(
                {"kind": DUPLICATE_HEADER, "line": header_line, "column": name, "indices": indices}
            )

    for line, cells in rows:
        if len(cells) != width:
            anomalies.append(
                {"kind": RAGGED_ROW, "line": line, "expected": width, "found": len(cells)}
            )

    columns: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [(line, row[index] if index < len(row) else "") for line, row in rows]
        null_lines = [line for line, value in cells if is_null(value)]
        present = [
            (line, value, infer_value_type(value)) for line, value in cells if not is_null(value)
        ]
        type_counts: dict[str, int] = {}
        for _, _, value_type in present:
            type_counts[value_type] = type_counts.get(value_type, 0) + 1
        column_type = _column_type(type_counts)

        bounds = []
        for line, value, value_type in present:
            if _matches(value_type, column_type):
                bounds.append(_typed(value, column_type))
            else:
                anomalies.append(
                    {
                        "kind": TYPE_DRIFT,
                        "line": line,
                        "column": name,
                        "index": index,
                        "expected": column_type,
                        "found": value_type,
                        "value": value,
                    }
                )

        null_rate = round(len(null_lines) / len(rows), 4) if rows else 0.0
        if rows and null_rate >= null_threshold:
            anomalies.append(
                {
                    "kind": HIGH_NULL,
                    "column": name,
                    "index": index,
                    "null_rate": null_rate,
                    "lines": null_lines,
                }
            )
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )

    anomalies.sort(
        key=lambda item: (
            ANOMALY_ORDER.index(item["kind"]),
            item.get("line", 0),
            item.get("index", -1),
        )
    )
    report.update(
        header_line=header_line,
        row_count=len(rows),
        column_count=width,
        columns=columns,
        anomalies=anomalies,
    )
    return report
