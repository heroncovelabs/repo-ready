"""Deterministic CSV schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib :mod:`csv` module and returns a
JSON-serializable report: per-column inferred type (``int``, ``float``,
``bool``, ``iso_date`` or ``string``), null rate, distinct count and min/max
bounds, plus anomalies (ragged rows, duplicate headers, high-null columns and
type-drift rows) carrying exact 1-based physical line numbers.  Columns are
reported in header order, so identical input yields identical output.
"""

from __future__ import annotations

import csv
import datetime
import io
import re
from typing import Any

__all__ = [
    "HIGH_NULL_THRESHOLD",
    "NULL_TOKENS",
    "infer_cell_type",
    "profile_csv",
]

HIGH_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "null", "none", "nan", "n/a", "na"})
_BOOL_TOKENS = frozenset({"true", "false"})
_INT_RE = re.compile(r"[+-]?\d+\Z")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?\Z")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
_ORDER = ["int", "float", "bool", "iso_date", "string"]


def infer_cell_type(value: str) -> str | None:
    """Return the type of one cell, or ``None`` when it is a null token."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if text.lower() in _BOOL_TOKENS:
        return "bool"
    if _INT_RE.match(text):
        return "int"
    if _FLOAT_RE.match(text):
        return "float"
    if _DATE_RE.match(text):
        try:
            datetime.date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(counts: dict[str, int]) -> str:
    if not counts:
        return "string"
    if set(counts) == {"int", "float"}:
        return "float"
    # Dominant type wins; ties break by fixed precedence for determinism.
    return max(_ORDER, key=lambda t: (counts.get(t, 0), -_ORDER.index(t)))


def _empty_report() -> dict[str, Any]:
    return {
        "columns": [],
        "row_count": 0,
        "header_line": None,
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }


def profile_csv(
    text: str,
    *,
    high_null_threshold: float = HIGH_NULL_THRESHOLD,
    delimiter: str = ",",
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    header_line = 0
    rows: list[tuple[int, list[str]]] = []
    ragged: list[dict[str, Any]] = []
    last_line = 0
    for row in reader:
        start = last_line + 1
        last_line = reader.line_num
        if not row:
            continue  # blank line
        if header is None:
            header, header_line = row, start
            continue
        rows.append((start, row))
        if len(row) != len(header):
            ragged.append({"line": start, "expected": len(header), "actual": len(row)})

    if header is None:
        return _empty_report()

    seen: dict[str, list[int]] = {}
    for idx, name in enumerate(header):
        seen.setdefault(name, []).append(idx)
    duplicates = [
        {"name": name, "indexes": idxs, "line": header_line}
        for name, idxs in seen.items()
        if len(idxs) > 1
    ]

    columns: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    for idx, name in enumerate(header):
        cells: list[tuple[int, str, str | None]] = []
        for line, row in rows:
            value = row[idx] if idx < len(row) else ""
            cells.append((line, value.strip(), infer_cell_type(value)))
        counts: dict[str, int] = {}
        for _, _, kind in cells:
            if kind is not None:
                counts[kind] = counts.get(kind, 0) + 1
        col_type = _column_type(counts)
        total = len(cells)
        nulls = sum(1 for _, _, k in cells if k is None)
        null_rate = round(nulls / total, 6) if total else 0.0
        non_null = [v for _, v, k in cells if k is not None]
        minimum: Any = None
        maximum: Any = None
        if non_null:
            if col_type in ("int", "float"):
                nums = [float(v) for _, v, k in cells if k in ("int", "float")]
                minimum, maximum = min(nums), max(nums)
                if col_type == "int":
                    minimum, maximum = int(minimum), int(maximum)
            elif col_type == "bool":
                flags = [v.lower() == "true" for v in non_null]
                minimum, maximum = min(flags), max(flags)
            else:
                minimum, maximum = min(non_null), max(non_null)
        columns.append(
            {
                "index": idx,
                "name": name,
                "type": col_type,
                "null_count": nulls,
                "null_rate": null_rate,
                "distinct_count": len(set(non_null)),
                "min": minimum,
                "max": maximum,
            }
        )
        if total and null_rate > high_null_threshold:
            high_null.append({"column": name, "index": idx, "null_rate": null_rate})
        for line, value, kind in cells:
            if kind is None or kind == col_type:
                continue
            if col_type == "float" and kind == "int":
                continue
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "index": idx,
                    "value": value,
                    "expected": col_type,
                    "actual": kind,
                }
            )

    drift.sort(key=lambda d: (d["line"], d["index"]))
    return {
        "columns": columns,
        "row_count": len(rows),
        "header_line": header_line,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
