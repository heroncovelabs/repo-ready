"""Deterministic CSV schema profiler and data-quality anomaly detector."""
from __future__ import annotations

import csv
import io
import re
from datetime import date
from typing import Any

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOLS = {"true", "false"}
_PRIORITY = ["int", "float", "bool", "iso_date", "string"]


def classify_value(value: str) -> str:
    """Return the type name of a non-null cell."""
    v = value.strip()
    if v.lower() in _BOOLS:
        return "bool"
    if _INT_RE.match(v):
        return "int"
    if _FLOAT_RE.match(v):
        return "float"
    if _DATE_RE.match(v):
        try:
            date.fromisoformat(v)
            return "iso_date"
        except ValueError:
            return "string"
    return "string"


def _bound(kind: str, values: list[str]) -> tuple[Any, Any]:
    if not values or kind == "bool":
        return None, None
    if kind == "int":
        nums: list[Any] = [int(v.strip()) for v in values]
    elif kind == "float":
        nums = [float(v.strip()) for v in values]
    else:
        stripped = [v.strip() if kind == "iso_date" else v for v in values]
        return min(stripped), max(stripped)
    return min(nums), max(nums)


def profile_csv(
    text: str,
    delimiter: str = ",",
    null_tokens: tuple[str, ...] = ("",),
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV text; returns a JSON-serializable report."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be within [0, 1]")
    nulls = set(null_tokens)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    rows: list[tuple[int, list[str]]] = []
    prev_end = 0
    for record in reader:
        start = prev_end + 1
        prev_end = reader.line_num
        if not record:
            continue
        if header is None:
            header = record
            header_line = start
            continue
        rows.append((start, record))

    report: dict[str, Any] = {
        "header_line": None,
        "row_count": len(rows),
        "column_count": 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift_rows": [],
        },
    }
    if header is None:
        return report
    report["header_line"] = header_line
    ncol = len(header)
    report["column_count"] = ncol
    anomalies = report["anomalies"]

    seen: dict[str, list[int]] = {}
    for i, name in enumerate(header):
        seen.setdefault(name, []).append(i)
    for name in sorted(seen, key=lambda n: seen[n][0]):
        if len(seen[name]) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "columns": seen[name], "line": header_line}
            )

    cells: list[list[tuple[int, str, str]]] = [[] for _ in range(ncol)]
    null_counts = [0] * ncol
    for line, rec in rows:
        if len(rec) != ncol:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": ncol, "actual": len(rec)}
            )
        for i in range(ncol):
            if i >= len(rec) or rec[i] in nulls:
                null_counts[i] += 1
            else:
                cells[i].append((line, rec[i], classify_value(rec[i])))

    drift: dict[int, list[dict[str, Any]]] = {}
    for i, name in enumerate(header):
        counts: dict[str, int] = {}
        for _, _, t in cells[i]:
            counts[t] = counts.get(t, 0) + 1
        if counts.get("float") and counts.get("int"):
            # numeric promotion: ints are valid floats
            counts["float"] += counts.pop("int")
        if counts:
            kind = max(_PRIORITY, key=lambda t: (counts.get(t, 0), -_PRIORITY.index(t)))
        else:
            kind = "string"
        compatible = {kind, "int"} if kind == "float" else {kind}
        good = [v for _, v, t in cells[i] if t in compatible]
        lo, hi = _bound(kind, good) if counts else (None, None)
        if kind == "string":
            lo, hi = _bound("string", [v for _, v, _ in cells[i]]) if counts else (None, None)
        for line, _, t in cells[i]:
            if kind != "string" and t not in compatible:
                drift.setdefault(line, []).append(
                    {"column": i, "name": name, "expected": kind, "actual": t}
                )
        total = len(rows)
        rate = null_counts[i] / total if total else 0.0
        if total and rate >= high_null_threshold and rate > 0:
            anomalies["high_null_columns"].append(
                {"column": i, "name": name, "null_rate": round(rate, 6)}
            )
        report["columns"].append(
            {
                "index": i,
                "name": name,
                "type": kind,
                "null_count": null_counts[i],
                "null_rate": round(rate, 6),
                "distinct_count": len({v for _, v, _ in cells[i]}),
                "min": lo,
                "max": hi,
            }
        )
    for line in sorted(drift):
        anomalies["type_drift_rows"].append({"line": line, "cells": drift[line]})
    return report
