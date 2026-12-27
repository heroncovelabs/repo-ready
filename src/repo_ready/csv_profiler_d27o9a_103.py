"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv_text`` takes CSV text (first record is the header) and returns a
JSON-serializable report built only from the standard library ``csv`` module.

Per column the report gives the inferred type (``int``, ``float``, ``bool``,
``iso_date`` or ``string``), null count and rate, distinct count and min/max
bounds.  A cell is null when it is empty after stripping whitespace.  The
column type is the most common type among its non-null cells, where ``int``
counts as ``float`` once the column holds a float.  Ties go to ``string``, the
most general type.  Every other non-null cell is reported as type drift with
its 1-based physical line number, including in short columns.

Anomalies reported: ragged rows (field count differs from the header; these
rows are excluded from column statistics), duplicate header names, and columns
whose null rate reaches the high-null threshold.  Blank lines are skipped.
Line numbers are 1-based physical lines where each record starts.  Column
order follows the header.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date
from typing import Any

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOL_VALUES = {"true": True, "false": False}

# Tie-break order for the dominant type: the most general type wins.
_TYPE_PRIORITY = ("string", "iso_date", "bool", "float", "int")


def _classify(value: str) -> tuple[str, Any]:
    """Return ``(type_name, parsed_value)`` for a non-null stripped cell."""
    if _INT_RE.fullmatch(value):
        return "int", int(value)
    if _FLOAT_RE.fullmatch(value):
        return "float", float(value)
    lowered = value.lower()
    if lowered in _BOOL_VALUES:
        return "bool", _BOOL_VALUES[lowered]
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string", value
        return "iso_date", value
    return "string", value


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        if fields:
            records.append((start, fields))
    return records


def profile_csv_text(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report."""
    if len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    records = _records(text, delimiter)
    if not records:
        return {
            "dialect": {"delimiter": delimiter},
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        }

    header_line, header = records[0]
    width = len(header)
    data = records[1:]

    ragged_rows: list[dict[str, int]] = []
    good_rows: list[tuple[int, list[str]]] = []
    for line, fields in data:
        if len(fields) != width:
            ragged_rows.append({"line": line, "expected": width, "actual": len(fields)})
        else:
            good_rows.append((line, fields))

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"line": header_line, "name": name, "columns": idxs}
        for name, idxs in positions.items()
        if len(idxs) > 1
    ]

    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []
    row_total = len(good_rows)

    for col in range(width):
        name = header[col]
        cells: list[tuple[int, str | None]] = []
        for line, fields in good_rows:
            raw = fields[col].strip()
            cells.append((line, raw if raw else None))

        parsed: list[tuple[int, str, str, Any]] = []  # line, raw, type, value
        for line, raw in cells:
            if raw is None:
                continue
            typ, value = _classify(raw)
            parsed.append((line, raw, typ, value))

        counts: dict[str, int] = {}
        for _, _, typ, _ in parsed:
            counts[typ] = counts.get(typ, 0) + 1
        if counts.get("float", 0) > 0 and "int" in counts:
            counts["float"] += counts.pop("int")
        dominant = "string"
        best = -1
        for typ in _TYPE_PRIORITY:
            if typ in counts and counts[typ] > best:
                dominant, best = typ, counts[typ]

        def matches(typ: str) -> bool:
            # int cells are float-compatible once the column is float.
            return typ == dominant or (dominant == "float" and typ == "int")

        bound_values: list[Any] = []
        drift_here = 0
        for line, raw, typ, value in parsed:
            if matches(typ):
                bound_values.append(float(value) if dominant == "float" else value)
            else:
                drift_here += 1
                type_drift.append({
                    "line": line,
                    "column": name,
                    "column_index": col + 1,
                    "expected_type": dominant,
                    "observed_type": typ,
                })

        nulls = sum(1 for _, raw in cells if raw is None)
        non_null = row_total - nulls
        null_rate = (nulls / row_total) if row_total else 0.0
        distinct = len({raw for _, raw in cells if raw is not None})
        lo = min(bound_values) if bound_values else None
        hi = max(bound_values) if bound_values else None
        column = {
            "index": col + 1,
            "name": name,
            "type": dominant,
            "rows": row_total,
            "non_null": non_null,
            "nulls": nulls,
            "null_rate": null_rate,
            "distinct": distinct,
            "min": lo,
            "max": hi,
            "drift_count": drift_here,
        }
        columns.append(column)
        if row_total and null_rate >= high_null_threshold:
            high_null.append({"name": name, "index": col + 1, "null_rate": null_rate})

    return {
        "dialect": {"delimiter": delimiter},
        "header_line": header_line,
        "row_count": row_total,
        "column_count": width,
        "columns": columns,
        "ragged_rows": ragged_rows,
        "duplicate_headers": duplicate_headers,
        "high_null_columns": high_null,
        "type_drift": type_drift,
    }
