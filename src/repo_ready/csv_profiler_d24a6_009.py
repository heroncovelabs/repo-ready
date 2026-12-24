"""Deterministic CSV schema profiler and data-quality anomaly detector.

``profile_csv`` infers per-column types (int, float, bool, iso_date, string),
null rates, distinct counts and min/max bounds, and reports ragged rows,
duplicate header names, high-null columns and type-drift rows with 1-based
physical line numbers.  Only the standard library is used.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import json
from typing import Any

HIGH_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "null", "none", "nan", "n/a", "na"})
BOOL_TOKENS = frozenset({"true", "false"})
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def _is_int(text: str) -> bool:
    try:
        int(text)
    except ValueError:
        return False
    return "_" not in text


def _is_float(text: str) -> bool:
    try:
        number = float(text)
    except ValueError:
        return False
    return "_" not in text and number == number and number not in (float("inf"), float("-inf"))


def _is_date(text: str) -> bool:
    if len(text) != 10:
        return False
    try:
        _dt.date.fromisoformat(text)
    except ValueError:
        return False
    return True


def classify(value: str) -> str:
    """Return the type of a single non-null cell."""
    text = value.strip()
    if text.lower() in BOOL_TOKENS:
        return "bool"
    if _is_int(text):
        return "int"
    if _is_float(text):
        return "float"
    if _is_date(text):
        return "iso_date"
    return "string"


def _convert(kind: str, value: str) -> Any:
    text = value.strip()
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "bool":
        return text.lower() == "true"
    if kind == "iso_date":
        return _dt.date.fromisoformat(text)
    return value


def _column_type(kinds: set[str]) -> str:
    if not kinds:
        return "string"
    if len(kinds) == 1:
        return next(iter(kinds))
    if kinds == {"int", "float"}:
        return "float"
    return "string"


def _empty_report(dialect: dict[str, Any]) -> dict[str, Any]:
    return {
        "dialect": dialect,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": [],
    }


def _sniff(text: str) -> dict[str, Any]:
    delimiter = ","
    try:
        delimiter = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
    except csv.Error:
        pass
    return {"delimiter": delimiter, "quotechar": '"'}


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return non-blank records with the 1-based line each one starts on."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    out: list[tuple[int, list[str]]] = []
    prev_end = 0
    for row in reader:
        start = prev_end + 1
        prev_end = reader.line_num
        if row:
            out.append((start, row))
    return out


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    if text.startswith("\ufeff"):
        text = text[1:]
    if delimiter is None:
        dialect = _sniff(text)
    else:
        dialect = {"delimiter": delimiter, "quotechar": '"'}
    if not text.strip():
        return _empty_report(dialect)

    records = _read_records(text, dialect["delimiter"])
    if not records:
        return _empty_report(dialect)
    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    anomalies: list[dict[str, Any]] = []

    seen: dict[str, list[int]] = {}
    for idx, name in enumerate(header):
        seen.setdefault(name, []).append(idx)
    for name, idxs in seen.items():
        if len(idxs) > 1:
            anomalies.append(
                {"type": "duplicate_header", "line": header_line, "column": name, "columns": idxs}
            )

    for line, row in rows:
        if len(row) != width:
            anomalies.append(
                {"type": "ragged_row", "line": line, "expected": width, "actual": len(row)}
            )

    columns: list[dict[str, Any]] = []
    for idx, name in enumerate(header):
        nulls = 0
        kinds: dict[str, int] = {}
        non_null: list[tuple[int, str, str]] = []
        for line, row in rows:
            value = row[idx] if idx < len(row) else ""
            if _is_null(value):
                nulls += 1
                continue
            kind = classify(value)
            kinds[kind] = kinds.get(kind, 0) + 1
            non_null.append((line, value, kind))
        col_type = _column_type(set(kinds))
        total = len(rows)
        null_rate = round(nulls / total, 6) if total else 0.0
        distinct = len({v.strip() for _, v, _ in non_null})

        min_v: Any = None
        max_v: Any = None
        if non_null:
            if col_type == "string":
                strings = [v for _, v, _ in non_null]
                min_v, max_v = min(strings), max(strings)
            else:
                values = [_convert(k, v) for _, v, k in non_null]
                min_v, max_v = min(values), max(values)
                if col_type == "iso_date":
                    min_v, max_v = min_v.isoformat(), max_v.isoformat()

        columns.append(
            {
                "index": idx,
                "name": name,
                "type": col_type,
                "null_count": nulls,
                "null_rate": null_rate,
                "distinct_count": distinct,
                "min": min_v,
                "max": max_v,
            }
        )

        if total and null_rate > high_null_threshold:
            anomalies.append(
                {"type": "high_null_column", "column": name, "index": idx, "null_rate": null_rate}
            )

        if len(kinds) > 1 and col_type != "float":
            dominant = sorted(kinds.items(), key=lambda kv: (-kv[1], TYPE_ORDER.index(kv[0])))[0][0]
            for line, value, kind in non_null:
                if kind != dominant:
                    anomalies.append(
                        {
                            "type": "type_drift",
                            "line": line,
                            "column": name,
                            "index": idx,
                            "expected": dominant,
                            "actual": kind,
                            "value": value,
                        }
                    )

    anomalies.sort(
        key=lambda a: (a.get("line", 0), a["type"], a.get("index", -1), str(a.get("column", "")))
    )
    return {
        "dialect": dialect,
        "row_count": len(rows),
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }


def profile_csv_json(text: str, **kwargs: Any) -> str:
    """Return the profile as deterministic JSON text."""
    return json.dumps(profile_csv(text, **kwargs), sort_keys=True, indent=2)
