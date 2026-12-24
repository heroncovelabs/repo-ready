"""Deterministic CSV schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report: per-column inferred type (``int``,
``float``, ``bool``, ``iso_date`` or ``string``), null rate, distinct count and
min/max bounds, plus anomalies (ragged rows, duplicate header names, high-null
columns and type-drift rows) carrying exact 1-based physical line numbers.
Columns are reported in header order, so identical input always yields
identical output.  Only the standard library is used.
"""

from __future__ import annotations

import csv
import datetime
import io
import json
from typing import Any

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


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def infer_cell_type(value: str) -> str | None:
    """Return the type of one cell, or ``None`` for a null cell."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if text.lower() in _BOOL_TOKENS:
        return "bool"
    try:
        int(text)
        return "int"
    except ValueError:
        pass
    try:
        number = float(text)
    except ValueError:
        number = None
    if number is not None and number == number and number not in (
        float("inf"),
        float("-inf"),
    ):
        return "float"
    if len(text) == 10:
        try:
            datetime.date.fromisoformat(text)
            return "iso_date"
        except ValueError:
            pass
    return "string"


def _column_type(types: set[str]) -> str:
    if not types:
        return "string"
    if len(types) == 1:
        return next(iter(types))
    if types == {"int", "float"}:
        return "float"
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


def _empty_report(delimiter: str) -> dict[str, Any]:
    return {
        "delimiter": delimiter,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": {
            "duplicate_headers": [],
            "ragged_rows": [],
            "high_null_columns": [],
            "type_drift_rows": [],
        },
    }


def profile_csv(
    text: str,
    delimiter: str = ",",
    high_null_threshold: float = HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    report = _empty_report(delimiter)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    header_line = 0
    rows: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        if not row:
            continue  # blank line
        if header is None:
            header = row
            header_line = start
        else:
            rows.append((start, row))
    if header is None:
        return report

    anomalies = report["anomalies"]
    seen: dict[str, list[int]] = {}
    for idx, name in enumerate(header):
        seen.setdefault(name, []).append(idx)
    for name, idxs in seen.items():
        if len(idxs) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "line": header_line, "columns": idxs}
            )

    width = len(header)
    for line, row in rows:
        if len(row) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(row)}
            )

    columns = []
    drift: dict[int, list[dict[str, Any]]] = {}
    for idx, name in enumerate(header):
        cells = [(line, row[idx]) for line, row in rows if idx < len(row)]
        total = len(rows)
        typed = [(line, v, infer_cell_type(v)) for line, v in cells]
        nulls = total - sum(1 for _, _, t in typed if t is not None)
        types = {t for _, _, t in typed if t is not None}
        kind = _column_type(types)
        values = [v.strip() for _, v, t in typed if t is not None]
        bounds_min: Any = None
        bounds_max: Any = None
        if values:
            if kind in ("int", "float", "bool"):
                conv = [_convert(v, kind) for v in values]
            else:
                conv = values
            bounds_min, bounds_max = min(conv), max(conv)
        null_rate = round(nulls / total, 6) if total else 0.0
        columns.append(
            {
                "index": idx,
                "name": name,
                "type": kind,
                "null_count": nulls,
                "null_rate": null_rate,
                "distinct_count": len(set(values)),
                "min": bounds_min,
                "max": bounds_max,
            }
        )
        if total and null_rate > high_null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "index": idx, "null_rate": null_rate}
            )
        if kind != "string" or len(types) <= 1:
            expected = {kind} if kind != "float" else {"float", "int"}
            for line, _, t in typed:
                if t is not None and t not in expected:
                    drift.setdefault(line, []).append(
                        {"column": name, "expected": kind, "actual": t}
                    )
        else:
            # Mixed column collapsed to string: flag cells off the dominant type.
            counts: dict[str, int] = {}
            for _, _, t in typed:
                if t is not None:
                    counts[t] = counts.get(t, 0) + 1
            dominant = sorted(counts, key=lambda k: (-counts[k], k))[0]
            for line, _, t in typed:
                if t is not None and t != dominant:
                    drift.setdefault(line, []).append(
                        {"column": name, "expected": dominant, "actual": t}
                    )

    for line in sorted(drift):
        anomalies["type_drift_rows"].append({"line": line, "cells": drift[line]})

    report["row_count"] = len(rows)
    report["column_count"] = width
    report["columns"] = columns
    return report


def profile_csv_json(text: str, **kwargs: Any) -> str:
    """Return :func:`profile_csv` as a canonical JSON string."""
    return json.dumps(profile_csv(text, **kwargs), sort_keys=True, indent=2)
