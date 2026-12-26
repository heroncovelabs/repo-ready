"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the standard library :mod:`csv` module
and returns a JSON-serializable report describing:

* the dialect (delimiter and quote character, sniffed unless given),
* one entry per header column, in column order, with the inferred type
  (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null count and
  rate, distinct count and min/max bounds,
* anomalies: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each tied to an exact 1-based physical line number.

The first non-blank record is the header.  Blank lines are skipped.  Cells
missing from short rows count as nulls; extra cells in long rows are ignored
for profiling but reported as ragged.  A record that spans several physical
lines (quoted newlines) is reported at the line on which it starts.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

TYPE_INT = "int"
TYPE_FLOAT = "float"
TYPE_BOOL = "bool"
TYPE_ISO_DATE = "iso_date"
TYPE_STRING = "string"

DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 65536
_TRUE_TOKENS = frozenset({"true", "yes"})
_FALSE_TOKENS = frozenset({"false", "no"})
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str:
    """Return the scalar type of a non-null, already stripped cell value."""
    lowered = value.lower()
    if lowered in _TRUE_TOKENS or lowered in _FALSE_TOKENS:
        return TYPE_BOOL
    if _INT_RE.fullmatch(value):
        return TYPE_INT
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return TYPE_FLOAT
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return TYPE_STRING
        return TYPE_ISO_DATE
    return TYPE_STRING


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` overrides dialect sniffing.  A cell is null when its
    stripped, lower-cased value is in ``null_tokens``.  Columns whose null
    rate is at least ``high_null_threshold`` are reported as high-null.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    dialect = _detect_dialect(text, delimiter)
    records = _read_records(text, dialect)
    report: dict[str, Any] = {
        "dialect": dialect,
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
    names = [name.strip() for name in header]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    anomalies["duplicate_headers"] = _duplicate_headers(names, header_line)

    for line, row in rows:
        if len(row) != len(names):
            anomalies["ragged_rows"].append(
                {"line": line, "expected_fields": len(names), "actual_fields": len(row)}
            )

    for index, name in enumerate(names):
        cells = []
        for line, row in rows:
            value = row[index].strip() if index < len(row) else ""
            cells.append((line, None if value.lower() in null_tokens else value))
        column, drift = _profile_column(index, name, cells)
        report["columns"].append(column)
        anomalies["type_drift"].extend(drift)
        if rows and column["null_rate"] >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"index": index, "name": name, "null_rate": column["null_rate"]}
            )
    return report


def _detect_dialect(text: str, delimiter: str | None) -> dict[str, str]:
    if delimiter is not None:
        return {"delimiter": delimiter, "quotechar": '"'}
    try:
        sniffed = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=_CANDIDATE_DELIMITERS)
    except csv.Error:
        return {"delimiter": ",", "quotechar": '"'}
    return {"delimiter": sniffed.delimiter, "quotechar": sniffed.quotechar or '"'}


def _read_records(text: str, dialect: dict[str, str]) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    records = []
    next_line = 1
    for fields in reader:
        if len(fields) > 1 or any(field.strip() for field in fields):
            records.append((next_line, fields))
        next_line = reader.line_num + 1
    return records


def _duplicate_headers(names: list[str], header_line: int) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    return [
        {"name": name, "indexes": indexes, "line": header_line}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str | None]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    typed = [(line, value, classify_value(value)) for line, value in cells if value is not None]
    null_count = len(cells) - len(typed)
    counts = Counter(kind for _, _, kind in typed)
    if TYPE_FLOAT in counts:
        counts[TYPE_FLOAT] += counts.pop(TYPE_INT, 0)

    dominant = None
    if counts:
        first_seen = {}
        for _, _, kind in typed:
            first_seen.setdefault(_widen(kind, counts), len(first_seen))
        dominant = max(counts, key=lambda kind: (counts[kind], -first_seen[kind]))

    drift = [
        {"line": line, "index": index, "name": name, "expected": dominant, "actual": kind}
        for line, _, kind in typed
        if _widen(kind, counts) != dominant
    ]
    column_type = dominant if dominant is not None and not drift else TYPE_STRING
    bounds = [_bound_value(value, column_type) for _, value, _ in typed]
    column = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / len(cells), 6) if cells else 0.0,
        "distinct_count": len({value for _, value, _ in typed}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    return column, drift


def _widen(kind: str, counts: Counter[str]) -> str:
    return TYPE_FLOAT if kind == TYPE_INT and TYPE_FLOAT in counts else kind


def _bound_value(value: str, column_type: str) -> Any:
    if column_type == TYPE_INT:
        return int(value)
    if column_type == TYPE_FLOAT:
        return float(value)
    if column_type == TYPE_BOOL:
        return value.lower() in _TRUE_TOKENS
    return value
