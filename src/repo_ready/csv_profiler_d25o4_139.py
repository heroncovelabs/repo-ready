"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` sniffs the delimiter, infers a type for every column
(``int``, ``float``, ``bool``, ``iso_date`` or ``string``), computes null
rates, distinct counts and min/max bounds, and reports anomalies (ragged
rows, duplicate header names, high-null columns and type-drift rows) with
1-based physical line numbers. The report contains only JSON-serializable
values and its columns are listed in header order.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

CANDIDATE_DELIMITERS = ",;\t|"
DEFAULT_DELIMITER = ","
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
SNIFF_SAMPLE_CHARS = 65536

NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
BOOL_TOKENS = {"true": True, "false": False}

# Tie-break order when two types are equally common in a column.
TYPE_PRIORITY = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def classify_value(value: str) -> str:
    """Return the type name of a single non-null cell."""
    text = value.strip()
    if text.lower() in BOOL_TOKENS:
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text) and math.isfinite(float(text)):
        return "float"
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _is_compatible(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type == "int" and column_type == "float")


def _infer_column_type(type_counts: Counter[str]) -> str:
    if not type_counts:
        return "string"
    if set(type_counts) == {"int", "float"}:
        return "float"
    return min(type_counts, key=lambda t: (-type_counts[t], TYPE_PRIORITY.index(t)))


def _convert(value: str, column_type: str) -> Any:
    text = value.strip()
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return BOOL_TOKENS[text.lower()]
    return text


def sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:SNIFF_SAMPLE_CHARS], delimiters=CANDIDATE_DELIMITERS)
    except csv.Error:
        return DEFAULT_DELIMITER
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for cells in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if cells:
            records.append((start_line, cells))
    return records


def _duplicate_headers(header: list[str], header_line: int) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    return [
        {"name": name, "line": header_line, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]], high_null_threshold: float
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    present = [(line, value.strip()) for line, value in cells if not is_null(value)]
    typed = [(line, value, classify_value(value)) for line, value in present]
    column_type = _infer_column_type(Counter(value_type for _, _, value_type in typed))

    drift = []
    bounded = []
    for line, value, value_type in typed:
        if _is_compatible(value_type, column_type):
            bounded.append(_convert(value, column_type))
        else:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "index": index,
                    "expected": column_type,
                    "actual": value_type,
                    "value": value,
                }
            )

    total = len(cells)
    null_count = total - len(present)
    null_rate = round(null_count / total, 6) if total else 0.0
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in present}),
        "min": min(bounded) if bounded else None,
        "max": max(bounded) if bounded else None,
    }
    return profile, drift, total > 0 and null_rate >= high_null_threshold


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank record is the header.

    Cells missing from short rows count as nulls; extra cells in long rows are
    ignored for column statistics. Both are reported as ragged rows.
    """
    delimiter = delimiter or sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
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
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    anomalies["duplicate_headers"] = _duplicate_headers(header, header_line)
    anomalies["ragged_rows"] = [
        {"line": line, "expected": len(header), "actual": len(cells)}
        for line, cells in rows
        if len(cells) != len(header)
    ]

    drift_rows = []
    for index, name in enumerate(header, start=1):
        cells = [(line, row[index - 1] if index <= len(row) else "") for line, row in rows]
        profile, drift, high_null = _profile_column(index, name, cells, high_null_threshold)
        report["columns"].append(profile)
        drift_rows.extend(drift)
        if high_null:
            anomalies["high_null_columns"].append(
                {"column": name, "index": index, "null_rate": profile["null_rate"]}
            )
    anomalies["type_drift"] = sorted(drift_rows, key=lambda d: (d["line"], d["index"]))
    return report
