"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Profiles CSV text using only the stdlib :mod:`csv` module: detects the
delimiter, infers a type per column (``int``, ``float``, ``bool``,
``iso_date`` or ``string``), and computes null rates, distinct counts and
min/max bounds.  It also reports anomalies with exact 1-based line numbers:
ragged rows, duplicate header names, high-null columns and type-drift cells.

The returned report contains only JSON-serializable values and is fully
deterministic: columns follow header order and anomalies are sorted.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
SNIFF_LINES = 20

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = {"true": True, "false": False}

# Tie-break order when two types are equally common: prefer the more general.
_TYPE_PRECEDENCE = ("string", "iso_date", "float", "int", "bool")
_ANOMALY_ORDER = ("duplicate_header", "ragged_row", "type_drift", "high_null")


def classify_value(value: str) -> str:
    """Return the scalar type of a non-null, stripped cell value."""
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, kind: str) -> Any:
    if kind == "bool":
        return _BOOL_VALUES[value.lower()]
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    return value


def _compatible(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type == "int" and column_type == "float")


def _infer_column_type(type_counts: Counter[str]) -> str:
    if not type_counts:
        return "string"
    counts = Counter(type_counts)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    return max(counts, key=lambda kind: (counts[kind], -_TYPE_PRECEDENCE.index(kind)))


def _detect_delimiter(text: str) -> str:
    sample = [line for line in text.splitlines() if line.strip()][:SNIFF_LINES]
    best, best_score = ",", (0, 0)
    for delimiter in CANDIDATE_DELIMITERS:
        rows = list(csv.reader(sample, delimiter=delimiter))
        width = len(rows[0]) if rows else 0
        if width < 2:
            continue
        score = (sum(1 for row in rows if len(row) == width), width)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for each non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if not row or (len(row) == 1 and not row[0].strip()):
            continue
        records.append((start_line, row))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] | set[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``null_tokens`` are matched case-insensitively against stripped cells.
    Columns whose null rate is at least ``high_null_threshold`` are flagged.
    """
    nulls = {token.lower() for token in null_tokens}
    delimiter = delimiter or _detect_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header_row = records[0]
    headers = [name.strip() for name in header_row]
    data = records[1:]
    width = len(headers)
    anomalies: list[dict[str, Any]] = []

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(headers, start=1):
        positions.setdefault(name, []).append(position)
    for name, where in positions.items():
        if len(where) > 1:
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "column": name,
                "position": where[0],
                "detail": {"positions": where},
            })

    cells: list[list[tuple[int, str, str]]] = [[] for _ in headers]
    null_counts = [0] * width
    for line, row in data:
        if len(row) != width:
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "column": None,
                "position": None,
                "detail": {"expected_fields": width, "actual_fields": len(row)},
            })
        for index in range(width):
            value = row[index].strip() if index < len(row) else ""
            if value.lower() in nulls:
                null_counts[index] += 1
            else:
                cells[index].append((line, value, classify_value(value)))

    row_count = len(data)
    columns = []
    for index, name in enumerate(headers):
        column_cells = cells[index]
        column_type = _infer_column_type(Counter(kind for _, _, kind in column_cells))
        conforming = []
        for line, value, kind in column_cells:
            if _compatible(kind, column_type):
                conforming.append(_convert(value, column_type))
            else:
                anomalies.append({
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "position": index + 1,
                    "detail": {"expected": column_type, "actual": kind, "value": value},
                })
        null_rate = round(null_counts[index] / row_count, 6) if row_count else 0.0
        if row_count and null_rate >= high_null_threshold:
            anomalies.append({
                "kind": "high_null",
                "line": None,
                "column": name,
                "position": index + 1,
                "detail": {"null_rate": null_rate, "threshold": high_null_threshold},
            })
        columns.append({
            "name": name,
            "position": index + 1,
            "type": column_type,
            "null_count": null_counts[index],
            "null_rate": null_rate,
            "distinct_count": len({value for _, value, _ in column_cells}),
            "min": min(conforming) if conforming else None,
            "max": max(conforming) if conforming else None,
        })

    anomalies.sort(key=lambda item: (
        item["line"] is None,
        item["line"] or 0,
        _ANOMALY_ORDER.index(item["kind"]),
        item["position"] or 0,
    ))
    report.update(header_line=header_line, row_count=row_count, columns=columns, anomalies=anomalies)
    return report
