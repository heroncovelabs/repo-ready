"""Deterministic CSV schema profiler and data-quality anomaly detector."""
from __future__ import annotations

import csv
import io
import re
from datetime import date
from typing import Any

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
_INT = re.compile(r"^[+-]?\d+$")
_FLOAT = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOL = {"true": True, "false": False}


def classify(value: str) -> str:
    s = value.strip()
    if _INT.match(s):
        return "int"
    if _FLOAT.match(s):
        return "float"
    if s.lower() in _BOOL:
        return "bool"
    if _DATE.match(s):
        try:
            date.fromisoformat(s)
            return "iso_date"
        except ValueError:
            return "string"
    return "string"


def _convert(value: str, kind: str) -> Any:
    s = value.strip()
    if kind == "int":
        return int(s)
    if kind == "float":
        return float(s)
    if kind == "bool":
        return _BOOL[s.lower()]
    return s if kind == "iso_date" else value


def _column_type(kinds: list[str]) -> str:
    if not kinds:
        return "string"
    counts = {k: kinds.count(k) for k in TYPE_ORDER}
    if counts["int"] + counts["float"] == len(kinds):
        return "float" if counts["float"] else "int"
    best = max(TYPE_ORDER, key=lambda k: (counts[k], -TYPE_ORDER.index(k)))
    if best in ("int", "float"):
        # numeric cells dominate only if int+float combined beat others
        num = counts["int"] + counts["float"]
        others = max(counts[k] for k in TYPE_ORDER[2:])
        if num > others:
            return "float" if counts["float"] else "int"
        return max(TYPE_ORDER[2:], key=lambda k: (counts[k], -TYPE_ORDER.index(k)))
    return best


def _compatible(kind: str, col_type: str) -> bool:
    return kind == col_type or (col_type == "float" and kind == "int")


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    null_tokens: tuple[str, ...] = ("",),
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV text; returns a JSON-serializable report."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be within [0, 1]")
    nulls = {t.strip().lower() for t in null_tokens}
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    rows: list[tuple[int, list[str]]] = []
    ragged: list[dict[str, Any]] = []
    prev_end = 0
    for rec in reader:
        start = prev_end + 1
        prev_end = reader.line_num
        if not rec:
            continue
        if header is None:
            header = rec
            continue
        if len(rec) != len(header):
            ragged.append({"line": start, "expected": len(header), "actual": len(rec)})
        rows.append((start, rec))

    report: dict[str, Any] = {
        "row_count": len(rows),
        "column_count": len(header or []),
        "columns": [],
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift_rows": [],
        },
    }
    if header is None:
        return report

    seen: dict[str, list[int]] = {}
    for i, name in enumerate(header):
        seen.setdefault(name, []).append(i)
    report["anomalies"]["duplicate_headers"] = [
        {"name": n, "indexes": idx, "line": 1}
        for n, idx in seen.items()
        if len(idx) > 1
    ]

    drift: list[dict[str, Any]] = []
    for ci, name in enumerate(header):
        values: list[tuple[int, str, str]] = []
        null_count = 0
        for line, rec in rows:
            if ci >= len(rec) or rec[ci].strip().lower() in nulls:
                null_count += 1
                continue
            values.append((line, rec[ci], classify(rec[ci])))
        col_type = _column_type([k for _, _, k in values])
        good = [_convert(v, k) if col_type != "float" else float(v.strip())
                for _, v, k in values if _compatible(k, col_type)]
        if col_type == "string":
            good = [v for _, v, _ in values]
        rate = round(null_count / len(rows), 6) if rows else 0.0
        report["columns"].append({
            "index": ci,
            "name": name,
            "type": col_type,
            "null_count": null_count,
            "null_rate": rate,
            "distinct_count": len({v for _, v, _ in values}),
            "min": min(good) if good else None,
            "max": max(good) if good else None,
        })
        if rows and rate >= high_null_threshold and null_count > 0:
            report["anomalies"]["high_null_columns"].append(
                {"index": ci, "name": name, "null_rate": rate})
        for line, v, k in values:
            if not _compatible(k, col_type):
                drift.append({"line": line, "column_index": ci, "column": name,
                              "expected": col_type, "actual": k, "value": v})
    drift.sort(key=lambda d: (d["line"], d["column_index"]))
    report["anomalies"]["type_drift_rows"] = drift
    return report
