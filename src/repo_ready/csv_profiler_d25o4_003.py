"""Deterministic CSV schema profiler and data-quality anomaly detector."""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import date
from typing import Any

HIGH_NULL_THRESHOLD = 0.5
_NULL_TOKENS = frozenset({"", "null", "none", "nan", "n/a", "na"})
_BOOL_TOKENS = frozenset({"true", "false"})
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")


def _is_null(value: str) -> bool:
    return value.strip().lower() in _NULL_TOKENS


def classify_value(value: str) -> str:
    """Return the narrowest type name for a non-null cell."""
    text = value.strip()
    if _INT_RE.match(text):
        return "int"
    if _FLOAT_RE.match(text):
        return "float"
    if text.lower() in _BOOL_TOKENS:
        return "bool"
    if _DATE_RE.match(text):
        try:
            date.fromisoformat(text)
            return "iso_date"
        except ValueError:
            return "string"
    return "string"


def _convert(value: str, kind: str) -> Any:
    text = value.strip()
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "bool":
        return text.lower() == "true"
    return text


def _resolve_type(counts: dict[str, int]) -> str:
    present = {k for k, v in counts.items() if v}
    if not present:
        return "string"
    if len(present) == 1:
        return next(iter(present))
    if present == {"int", "float"}:
        return "float"
    # Dominant type: most frequent, ties broken by fixed order.
    return max(_TYPE_ORDER, key=lambda k: (counts.get(k, 0), -_TYPE_ORDER.index(k)))


def _compatible(kind: str, resolved: str) -> bool:
    return kind == resolved or (kind == "int" and resolved == "float")


def profile_csv(text: str, high_null_threshold: float = HIGH_NULL_THRESHOLD) -> dict[str, Any]:
    """Profile CSV text and return a JSON-serializable report."""
    report: dict[str, Any] = {
        "header": [],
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
    if not text or not text.strip():
        return report

    reader = csv.reader(io.StringIO(text, newline=""))
    header: list[str] | None = None
    header_line = 0
    rows: list[tuple[int, list[str]]] = []
    for row in reader:
        line = reader.line_num
        if not row:
            continue
        if header is None:
            header = row
            header_line = line
            continue
        rows.append((line, row))
    if header is None:
        return report
    report["header_line"] = header_line
    report["header"] = list(header)
    ncols = len(header)
    anomalies = report["anomalies"]

    seen: dict[str, list[int]] = {}
    for idx, name in enumerate(header):
        seen.setdefault(name, []).append(idx)
    for name in sorted(seen, key=lambda n: seen[n][0]):
        if len(seen[name]) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "columns": seen[name], "line": header_line}
            )

    cells: list[list[tuple[int, str]]] = [[] for _ in range(ncols)]
    for line, row in rows:
        if len(row) != ncols:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": ncols, "actual": len(row)}
            )
        for i in range(ncols):
            cells[i].append((line, row[i] if i < len(row) else ""))
    report["row_count"] = len(rows)

    for i, name in enumerate(header):
        col = cells[i]
        counts = {k: 0 for k in _TYPE_ORDER}
        nulls = 0
        distinct: set[str] = set()
        typed: list[tuple[int, str, str]] = []
        for line, value in col:
            if _is_null(value):
                nulls += 1
                continue
            kind = classify_value(value)
            counts[kind] += 1
            distinct.add(value.strip())
            typed.append((line, value, kind))
        resolved = _resolve_type(counts)
        total = len(col)
        null_rate = round(nulls / total, 6) if total else 0.0
        values = [_convert(v, resolved) for _, v, k in typed if _compatible(k, resolved)]
        min_v = max_v = None
        if values:
            min_v, max_v = min(values), max(values)
        report["columns"].append(
            {
                "index": i,
                "name": name,
                "type": resolved,
                "null_count": nulls,
                "null_rate": null_rate,
                "distinct_count": len(distinct),
                "min": min_v,
                "max": max_v,
            }
        )
        if total and null_rate > high_null_threshold:
            anomalies["high_null_columns"].append(
                {"index": i, "name": name, "null_rate": null_rate}
            )
        for line, value, kind in typed:
            if not _compatible(kind, resolved):
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "column": i,
                        "name": name,
                        "value": value,
                        "expected": resolved,
                        "actual": kind,
                    }
                )
    anomalies["type_drift"].sort(key=lambda a: (a["line"], a["column"]))
    return report


def profile_csv_json(text: str) -> str:
    """Return the profile as a canonical JSON string."""
    return json.dumps(profile_csv(text), sort_keys=True, separators=(",", ":"))
