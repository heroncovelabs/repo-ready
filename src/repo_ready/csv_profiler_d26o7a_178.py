"""Deterministic CSV schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the standard library ``csv`` module and
returns a JSON-serializable report: per-column inferred type (``int``,
``float``, ``bool``, ``iso_date`` or ``string``), null rate, distinct count and
min/max bounds, plus anomalies (ragged rows, duplicate headers, high-null
columns and type-drift rows) carrying exact 1-based physical line numbers.
Columns are reported in header order; identical input gives identical output.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import date, datetime

__all__ = [
    "HIGH_NULL_THRESHOLD",
    "NULL_TOKENS",
    "infer_cell_type",
    "profile_csv",
    "profile_csv_json",
]

HIGH_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "null", "none", "nan", "n/a", "na"})
_BOOL_TOKENS = frozenset({"true", "false"})
_NUMERIC = ("int", "float")
_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
_KIND_ORDER = {
    "duplicate_header": 0,
    "ragged_row": 1,
    "high_null_column": 2,
    "type_drift": 3,
}


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def _is_int(text: str) -> bool:
    if "_" in text:
        return False
    try:
        int(text)
    except ValueError:
        return False
    return True


def _is_float(text: str) -> bool:
    if "_" in text:
        return False
    try:
        number = float(text)
    except ValueError:
        return False
    return number == number and number not in (float("inf"), float("-inf"))


def _parse_date(text: str) -> date | None:
    try:
        if len(text) == 10:
            return date.fromisoformat(text)
        return datetime.fromisoformat(text).date()
    except ValueError:
        return None


def infer_cell_type(value: str) -> str | None:
    """Return the type of one cell, or ``None`` when the cell is null."""
    if _is_null(value):
        return None
    text = value.strip()
    if text.lower() in _BOOL_TOKENS:
        return "bool"
    if _is_int(text):
        return "int"
    if _is_float(text):
        return "float"
    if _parse_date(text) is not None:
        return "iso_date"
    return "string"


def _column_type(counts: dict[str, int]) -> str:
    present = set(counts)
    if len(present) == 1:
        return next(iter(present))
    if present and present <= set(_NUMERIC):
        return "float"
    return "string"


def _majority(counts: dict[str, int]) -> str | None:
    """Dominant type; ties break by a fixed type order for determinism."""
    best = None
    for kind in _TYPE_ORDER:
        if counts.get(kind) and (best is None or counts[kind] > counts[best]):
            best = kind
    return best


def _bounds(column_type: str, values: list[str]) -> tuple:
    if not values:
        return None, None
    if column_type == "int":
        nums = [int(v) for v in values]
        return min(nums), max(nums)
    if column_type == "float":
        nums = [float(v) for v in values]
        return min(nums), max(nums)
    if column_type == "iso_date":
        keyed = sorted((_parse_date(v), v) for v in values)
        return keyed[0][1], keyed[-1][1]
    return min(values), max(values)


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = HIGH_NULL_THRESHOLD,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    header_line = 0
    rows: list[tuple[int, list[str]]] = []
    for fields in reader:
        if not fields:  # blank line
            continue
        if header is None:
            header = fields
            header_line = reader.line_num
            continue
        rows.append((reader.line_num, fields))

    if header is None:
        return {
            "anomalies": [],
            "column_count": 0,
            "columns": [],
            "delimiter": delimiter,
            "row_count": 0,
        }

    width = len(header)
    anomalies: list[dict] = []
    seen: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "index": index,
                    "first_index": seen[name],
                }
            )
        else:
            seen[name] = index

    cells: list[list[tuple[int, str]]] = [[] for _ in range(width)]
    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": width,
                    "actual": len(fields),
                }
            )
        for index in range(width):
            value = fields[index] if index < len(fields) else ""
            cells[index].append((line, value))

    columns = []
    for index, name in enumerate(header):
        counts: dict[str, int] = {}
        nulls = 0
        typed: list[tuple[int, str, str]] = []
        for line, value in cells[index]:
            kind = infer_cell_type(value)
            if kind is None:
                nulls += 1
                continue
            counts[kind] = counts.get(kind, 0) + 1
            typed.append((line, value.strip(), kind))
        non_null = [value for _, value, _ in typed]
        column_type = _column_type(counts) if counts else "string"
        total = len(cells[index])
        null_rate = round(nulls / total, 6) if total else 0.0
        low, high = _bounds(column_type, non_null)
        if total and null_rate > high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null_column",
                    "column": name,
                    "index": index,
                    "null_rate": null_rate,
                }
            )
        expected = _majority(counts)
        if len(counts) > 1 and expected is not None:
            for line, value, kind in typed:
                if kind == expected or (kind in _NUMERIC and expected in _NUMERIC):
                    continue
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "index": index,
                        "expected": expected,
                        "actual": kind,
                        "value": value,
                    }
                )
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": nulls,
                "null_rate": null_rate,
                "distinct_count": len(set(non_null)),
                "min": low,
                "max": high,
            }
        )

    anomalies.sort(
        key=lambda a: (_KIND_ORDER[a["kind"]], a.get("line", 0), a["index"] if "index" in a else 0)
    )
    return {
        "anomalies": anomalies,
        "column_count": width,
        "columns": columns,
        "delimiter": delimiter,
        "row_count": len(rows),
    }


def profile_csv_json(text: str, **kwargs) -> str:
    """Return :func:`profile_csv` as canonical, sorted-key JSON."""
    return json.dumps(profile_csv(text, **kwargs), sort_keys=True, indent=2)
