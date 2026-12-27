"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Uses only the standard library. Given CSV text, it infers per-column types,
null rates, distinct counts and min/max bounds, and reports anomalies:
ragged rows, duplicate header names, high-null columns and type-drift cells.
All reported line numbers are exact 1-based physical line numbers of the
record start in the input text.

Type inference rules
--------------------
* A cell is null when it is empty after stripping whitespace.
* Each non-null cell is classified as ``bool`` (true/false), ``int``,
  ``float``, ``iso_date`` (YYYY-MM-DD) or ``string``.
* The column type is the most common cell type among its non-null cells.
  When a column holds at least one float, int cells count as float.
  Ties are broken by ``TYPE_PRIORITY`` (earlier wins).
* Every non-null cell whose type does not match the column type (after the
  int-as-float rule) is type drift and is reported with its line number.
  No minimum share or minimum row count is required.
* A column with no non-null cells is typed ``string``.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv", "TYPE_PRIORITY", "DEFAULT_HIGH_NULL_THRESHOLD"]

TYPE_PRIORITY: tuple[str, ...] = ("int", "float", "bool", "iso_date", "string")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
DELIMITER_CANDIDATES = ",;\t|"

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = {"true", "false"}


def _classify(value: str) -> str:
    """Return the cell type of a non-null, stripped value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    """Pick a delimiter from the first line; fall back to a comma."""
    first_line = text.splitlines()[0] if text.strip() else ""
    best, best_count = ",", 0
    for candidate in DELIMITER_CANDIDATES:
        count = first_line.count(candidate)
        if count > best_count:
            best, best_count = candidate, count
    return best


def _column_type(counts: Counter) -> str:
    if counts.get("float"):
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return "string"
    best_count = max(counts.values())
    for kind in TYPE_PRIORITY:
        if counts.get(kind, 0) == best_count:
            return kind
    return "string"  # pragma: no cover - unreachable


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV text and return a JSON-serializable report.

    The first record is the header. Blank lines are skipped. Data rows that
    are shorter than the header are ragged: missing cells count as null.
    Extra cells beyond the header are ignored (and the row is reported).
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)

    reader = csv.reader(io.StringIO(text), delimiter=delimiter, strict=False)
    records: list[tuple[int, list[str]]] = []
    prev_line = 0
    for row in reader:
        start_line = prev_line + 1
        prev_line = reader.line_num
        if not row:
            continue
        records.append((start_line, row))

    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
        "header": [],
        "row_count": 0,
        "columns": [],
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
        "high_null_threshold": high_null_threshold,
    }
    if not records:
        return report

    _, header = records[0]
    header = [h.strip() for h in header]
    report["header"] = header
    width = len(header)

    seen: dict[str, int] = {}
    for name in header:
        seen[name] = seen.get(name, 0) + 1
    report["duplicate_headers"] = [
        {"name": name, "count": count}
        for name, count in seen.items()
        if count > 1
    ]

    data = records[1:]
    report["row_count"] = len(data)

    # cells[col] = (line, stripped value), or (line, None) when the row is short
    cells: list[list[tuple[int, str | None]]] = [[] for _ in range(width)]
    for line, row in data:
        if len(row) != width:
            report["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(row)}
            )
        for col in range(width):
            if col < len(row):
                cells[col].append((line, row[col].strip()))
            else:
                cells[col].append((line, None))

    row_count = len(data)
    for col, name in enumerate(header):
        values = cells[col]
        non_null = [(ln, v) for ln, v in values if v]
        null_count = row_count - len(non_null)
        kinds = [(ln, v, _classify(v)) for ln, v in non_null]
        counts: Counter = Counter(kind for _, _, kind in kinds)
        col_type = _column_type(counts)

        # A value is compatible with the column type if its kind matches,
        # or it is an int inside a float column.
        def compatible(kind: str) -> bool:
            if kind == col_type:
                return True
            return col_type == "float" and kind == "int"

        drift_lines = []
        for ln, v, kind in kinds:
            if not compatible(kind):
                drift_lines.append(ln)
                report["type_drift"].append(
                    {
                        "line": ln,
                        "column": name,
                        "value": v,
                        "detected": kind,
                        "expected": col_type,
                    }
                )

        matching = [(ln, v) for ln, v, kind in kinds if compatible(kind)]
        distinct = len({v for _, v in non_null})
        null_rate = (null_count / row_count) if row_count else 0.0
        bounds_min: Any = None
        bounds_max: Any = None
        if matching and col_type in ("int", "float", "iso_date", "string"):
            # ISO dates and strings compare correctly as text.
            convert = {"int": int, "float": float}.get(col_type, str)
            typed = [convert(v) for _, v in matching]
            bounds_min = min(typed)
            bounds_max = max(typed)

        if row_count and null_rate >= high_null_threshold:
            report["high_null_columns"].append(name)

        report["columns"].append(
            {
                "index": col,
                "name": name,
                "type": col_type,
                "non_null_count": len(non_null),
                "null_count": null_count,
                "null_rate": round(null_rate, 6),
                "distinct_count": distinct,
                "min": bounds_min,
                "max": bounds_max,
                "drift_lines": drift_lines,
            }
        )

    return report
