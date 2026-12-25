"""Deterministic CSV schema profiler and data-quality anomaly detector."""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def _parse_date(value: str) -> date | None:
    if not _DATE_RE.match(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _value_type(value: str) -> str:
    v = value.strip()
    if v.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.match(v):
        return "int"
    if _FLOAT_RE.match(v):
        try:
            float(v)
            return "float"
        except ValueError:  # pragma: no cover
            return "string"
    if _parse_date(v) is not None:
        return "iso_date"
    return "string"


def _column_type(counts: Counter) -> str:
    if not counts:
        return "string"
    numeric = counts.get("int", 0) + counts.get("float", 0)
    merged = {
        "float": numeric if counts.get("float", 0) else 0,
        "int": 0 if counts.get("float", 0) else counts.get("int", 0),
        "bool": counts.get("bool", 0),
        "iso_date": counts.get("iso_date", 0),
        "string": counts.get("string", 0),
    }
    return max(TYPE_ORDER, key=lambda t: (merged[t], -TYPE_ORDER.index(t)))


def _compatible(col_type: str, vtype: str) -> bool:
    return vtype == col_type or (col_type == "float" and vtype == "int")


def _bound(col_type: str, values: list[str]) -> tuple[Any, Any]:
    if col_type in ("int", "float"):
        nums: list[Any] = []
        for v in values:
            t = _value_type(v)
            if t == "int":
                nums.append(float(v) if col_type == "float" else int(v))
            elif t == "float":
                nums.append(float(v))
        return (min(nums), max(nums)) if nums else (None, None)
    if col_type == "iso_date":
        ds = [d for d in (_parse_date(v.strip()) for v in values) if d]
        return (min(ds).isoformat(), max(ds).isoformat()) if ds else (None, None)
    if col_type == "string":
        return (min(values), max(values)) if values else (None, None)
    return None, None


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV text. Line numbers are 1-based physical lines where a record starts."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if not 0 <= null_threshold <= 1:
        raise ValueError("null_threshold must be between 0 and 1")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    header_line = 0
    rows: list[tuple[int, list[str]]] = []
    prev_end = 0
    for record in reader:
        start = prev_end + 1
        prev_end = reader.line_num
        if not record:
            continue
        if header is None:
            header, header_line = record, start
        else:
            rows.append((start, record))

    anomalies: list[dict[str, Any]] = []
    if header is None:
        return {
            "delimiter": delimiter,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": [],
        }

    width = len(header)
    seen: dict[str, int] = {}
    for idx, name in enumerate(header):
        if name in seen:
            anomalies.append({
                "kind": "duplicate_header", "line": header_line, "column": idx,
                "name": name, "detail": f"duplicate of column {seen[name]}",
            })
        else:
            seen[name] = idx

    for line, rec in rows:
        if len(rec) != width:
            anomalies.append({
                "kind": "ragged_row", "line": line, "column": None, "name": None,
                "detail": f"expected {width} fields, found {len(rec)}",
            })

    columns: list[dict[str, Any]] = []
    total = len(rows)
    for idx, name in enumerate(header):
        non_null: list[tuple[int, str]] = []
        null_lines: list[int] = []
        for line, rec in rows:
            if idx >= len(rec) or _is_null(rec[idx]):
                null_lines.append(line)
            else:
                non_null.append((line, rec[idx]))
        counts = Counter(_value_type(v) for _, v in non_null)
        ctype = _column_type(counts)
        values = [v for _, v in non_null]
        lo, hi = _bound(ctype, values)
        rate = round(len(null_lines) / total, 6) if total else 0.0
        columns.append({
            "index": idx,
            "name": name,
            "type": ctype,
            "null_count": len(null_lines),
            "null_rate": rate,
            "distinct_count": len({v.strip() for v in values}),
            "min": lo,
            "max": hi,
        })
        if total and rate >= null_threshold and null_lines:
            anomalies.append({
                "kind": "high_null", "line": header_line, "column": idx, "name": name,
                "detail": f"null rate {rate}", "lines": null_lines,
            })
        for line, v in non_null:
            vt = _value_type(v)
            if not _compatible(ctype, vt) and ctype != "string":
                anomalies.append({
                    "kind": "type_drift", "line": line, "column": idx, "name": name,
                    "detail": f"expected {ctype}, found {vt}",
                })

    anomalies.sort(key=lambda a: (a["line"], a["kind"], -1 if a["column"] is None else a["column"]))
    return {
        "delimiter": delimiter,
        "row_count": total,
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }
