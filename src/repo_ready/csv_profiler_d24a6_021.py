"""Deterministic CSV schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib :mod:`csv` module and returns a
JSON-serializable report: per-column inferred type (``int``, ``float``,
``bool``, ``iso_date`` or ``string``), null rate, distinct count and min/max
bounds, plus anomalies (ragged rows, duplicate headers, high-null columns and
type-drift rows) carrying exact 1-based physical line numbers.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import re
from typing import Any

__all__ = ["HIGH_NULL_THRESHOLD", "detect_dialect", "infer_value_type", "profile_csv"]

HIGH_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "null", "none", "nan", "n/a", "na"})
_BOOLS = frozenset({"true", "false"})
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def infer_value_type(value: str) -> str | None:
    """Return the type of one cell, or ``None`` for a null cell."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if text.lower() in _BOOLS:
        return "bool"
    if _INT_RE.match(text):
        return "int"
    if _FLOAT_RE.match(text):
        return "float"
    if _DATE_RE.match(text):
        try:
            _dt.date.fromisoformat(text)
            return "iso_date"
        except ValueError:
            return "string"
    return "string"


def detect_dialect(text: str) -> dict[str, Any]:
    """Detect the delimiter among ``, ; tab |`` (default ``,``)."""
    sample = text.split("\n", 1)[0] if text else ""
    best, best_count = ",", 0
    for delim in (",", ";", "\t", "|"):
        count = sample.count(delim)
        if count > best_count:
            best, best_count = delim, count
    return {"delimiter": best, "quotechar": '"'}


def _merge_types(types: set[str]) -> str:
    if not types:
        return "string"
    if len(types) == 1:
        return next(iter(types))
    if types == {"int", "float"}:
        return "float"
    return "string"


def _majority(counts: dict[str, int]) -> str:
    # Most common type; ties broken by name for determinism.
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _convert(value: str, kind: str) -> Any:
    text = value.strip()
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "bool":
        return text.lower()
    return text


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    dialect = detect_dialect(text)
    if delimiter is not None:
        dialect["delimiter"] = delimiter
    report: dict[str, Any] = {
        "dialect": dialect,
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
    if not text.strip():
        return report

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=dialect["delimiter"])
    header: list[str] | None = None
    header_line = 0
    prev_end = 0
    rows: list[tuple[int, list[str]]] = []
    for row in reader:
        end = reader.line_num
        start = prev_end + 1
        prev_end = end
        if not row:
            continue
        if header is None:
            header, header_line = row, start
        else:
            rows.append((start, row))
    if header is None:
        return report

    anomalies = report["anomalies"]
    seen: dict[str, list[int]] = {}
    for idx, name in enumerate(header):
        seen.setdefault(name, []).append(idx)
    for name in sorted(seen):
        if len(seen[name]) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "indexes": seen[name], "line": header_line}
            )

    ncols = len(header)
    values: list[list[tuple[int, str]]] = [[] for _ in range(ncols)]
    nulls = [0] * ncols
    for line, row in rows:
        if len(row) != ncols:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": ncols, "found": len(row)}
            )
        for i in range(ncols):
            cell = row[i] if i < len(row) else ""
            if _is_null(cell):
                nulls[i] += 1
            else:
                values[i].append((line, cell))

    total = len(rows)
    for i, name in enumerate(header):
        cells = values[i]
        counts: dict[str, int] = {}
        kinds: list[str] = []
        for _, cell in cells:
            kind = infer_value_type(cell) or "string"
            kinds.append(kind)
            counts[kind] = counts.get(kind, 0) + 1
        col_type = _merge_types(set(counts))
        if len(counts) > 1 and set(counts) != {"int", "float"}:
            major = _majority(counts)
            for (line, _), kind in zip(cells, kinds):
                if kind != major and {kind, major} != {"int", "float"}:
                    anomalies["type_drift_rows"].append(
                        {"line": line, "column": name, "index": i, "expected": major}
                    )
        distinct = {c.strip() for _, c in cells}
        lo = hi = None
        if cells and col_type != "string":
            conv = sorted(_convert(c, col_type) for _, c in cells)
            lo, hi = conv[0], conv[-1]
        elif cells:
            ordered = sorted(distinct)
            lo, hi = ordered[0], ordered[-1]
        rate = round(nulls[i] / total, 6) if total else 0.0
        report["columns"].append(
            {
                "index": i,
                "name": name,
                "type": col_type,
                "null_count": nulls[i],
                "null_rate": rate,
                "distinct_count": len(distinct),
                "min": lo,
                "max": hi,
            }
        )
        if total and rate > high_null_threshold:
            anomalies["high_null_columns"].append(
                {"index": i, "name": name, "null_rate": rate}
            )

    anomalies["type_drift_rows"].sort(key=lambda a: (a["line"], a["index"]))
    report["row_count"] = total
    report["column_count"] = ncols
    return report
