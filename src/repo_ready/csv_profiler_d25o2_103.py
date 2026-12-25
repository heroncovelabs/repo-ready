"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` sniffs the dialect of CSV text, treats the first non-blank row
as the header and profiles every column in header order: inferred type
(``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null rate,
distinct count and min/max bounds.  It also reports data-quality anomalies:

* ragged rows whose cell count differs from the header,
* duplicate header names,
* columns whose null rate reaches a threshold,
* type-drift cells whose type disagrees with the column's inferred type.

Line numbers are 1-based physical lines of the input; a record spanning
several lines (quoted newlines) is reported at the line where it starts.
Only the standard library ``csv`` module is used for parsing, and the report
contains only JSON-serializable values in a deterministic order.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
DEFAULT_NULL_THRESHOLD = 0.5
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 64 * 1024

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def infer_value_type(value: str) -> str | None:
    """Return the type name of a single cell, or ``None`` when it is null."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if text.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` overrides dialect sniffing.  A column is flagged as
    high-null when its null rate is at least ``null_threshold``.
    """
    dialect = _sniff_dialect(text, delimiter)
    records = _read_records(text, dialect)
    report: dict[str, Any] = {
        "dialect": {"delimiter": dialect.delimiter, "quotechar": dialect.quotechar},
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

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    anomalies["duplicate_headers"] = _duplicate_headers(header, header_line)

    width = len(header)
    for line, cells in rows:
        if len(cells) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(cells)}
            )

    for index, name in enumerate(header):
        cells = [(line, cells[index] if index < len(cells) else "") for line, cells in rows]
        column, drift = _profile_column(index + 1, name, cells)
        report["columns"].append(column)
        anomalies["type_drift"].extend(drift)
        if rows and column["null_rate"] >= null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "index": index + 1, "null_rate": column["null_rate"]}
            )
    return report


def _sniff_dialect(text: str, delimiter: str | None) -> type[csv.Dialect]:
    if delimiter is not None:
        return type("_OverrideDialect", (csv.excel,), {"delimiter": delimiter})
    try:
        return csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return csv.excel


def _read_records(text: str, dialect: type[csv.Dialect]) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), dialect)
    records = []
    previous_end = 0
    for cells in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if cells and any(cell.strip() for cell in cells):
            records.append((start, cells))
    return records


def _duplicate_headers(header: list[str], line: int) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index + 1)
    return [
        {"name": name, "line": line, "indexes": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]


def _compatible(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type == "int" and column_type == "float")


def _column_type(type_counts: Counter[str]) -> str:
    if not type_counts:
        return "string"
    candidates = set(type_counts)
    if "int" in candidates:
        candidates.add("float")

    def score(column_type: str) -> tuple[int, int]:
        matched = sum(n for t, n in type_counts.items() if _compatible(t, column_type))
        return matched, -TYPE_ORDER.index(column_type)

    return max(sorted(candidates, key=TYPE_ORDER.index), key=score)


def _bound(text: str, column_type: str) -> Any:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    typed = []
    for line, raw in cells:
        value_type = infer_value_type(raw)
        if value_type is not None:
            typed.append((line, raw.strip(), value_type))

    type_counts = Counter(value_type for _, _, value_type in typed)
    column_type = _column_type(type_counts)
    drift = [
        {
            "line": line,
            "column": name,
            "index": index,
            "expected": column_type,
            "actual": value_type,
            "value": text,
        }
        for line, text, value_type in typed
        if not _compatible(value_type, column_type)
    ]
    bounds = [
        _bound(text, column_type)
        for _, text, value_type in typed
        if column_type == "string" or _compatible(value_type, column_type)
    ]
    null_count = len(cells) - len(typed)
    column = {
        "index": index,
        "name": name,
        "type": column_type,
        "type_counts": {t: type_counts[t] for t in TYPE_ORDER if type_counts[t]},
        "null_count": null_count,
        "null_rate": round(null_count / len(cells), 6) if cells else 0.0,
        "distinct_count": len({text for _, text, _ in typed}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    return column, drift
