"""Deterministic CSV schema profiler and data-quality anomaly detector."""

from __future__ import annotations

import csv
import datetime as _dt
import io
import re
from collections import Counter
from typing import Any

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOLS = {"true": True, "false": False}
_PRIORITY = ["int", "float", "bool", "iso_date", "string"]


class CsvProfileError(ValueError):
    """Raised for invalid profiler arguments or unparseable CSV."""


def classify_cell(value: str) -> str:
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
            _dt.date.fromisoformat(v)
            return "iso_date"
        except ValueError:
            return "string"
    return "string"


def _convert(value: str, kind: str) -> Any:
    v = value.strip()
    if kind == "int":
        return int(v)
    if kind == "float":
        return float(v)
    if kind == "bool":
        return _BOOLS[v.lower()]
    return v


def _column_type(counts: Counter) -> str:
    if not counts:
        return "string"
    if set(counts) <= {"int", "float"}:
        return "float" if "float" in counts else "int"
    best = max(counts.values())
    for kind in _PRIORITY:
        if counts.get(kind) == best:
            return kind
    return "string"  # pragma: no cover


def _compatible(cell: str, column: str) -> bool:
    return cell == column or (column == "float" and cell == "int")


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV text; returns a JSON-serializable report."""
    if not isinstance(text, str):
        raise CsvProfileError("text must be a string")
    if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in "\r\n\"":
        raise CsvProfileError("delimiter must be a single non-quote character")
    if isinstance(null_threshold, bool) or not isinstance(null_threshold, (int, float)):
        raise CsvProfileError("null_threshold must be a number")
    if not 0 <= null_threshold <= 1:
        raise CsvProfileError("null_threshold must be within [0, 1]")

    report: dict[str, Any] = {
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift_rows": [],
        },
    }
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    header: list[str] | None = None
    rows: list[tuple[int, list[str]]] = []
    prev_end = 0
    try:
        for record in reader:
            start = prev_end + 1
            prev_end = reader.line_num
            if not record:
                continue
            if header is None:
                header = record
                header_line = start
            else:
                rows.append((start, record))
    except csv.Error as exc:
        raise CsvProfileError(f"invalid CSV near line {reader.line_num}: {exc}") from exc

    if header is None:
        return report

    width = len(header)
    anomalies = report["anomalies"]
    seen: dict[str, list[int]] = {}
    for idx, name in enumerate(header):
        seen.setdefault(name, []).append(idx + 1)
    for name in sorted(n for n, pos in seen.items() if len(pos) > 1):
        anomalies["duplicate_headers"].append(
            {"name": name, "line": header_line, "positions": seen[name]}
        )

    cells: list[list[tuple[int, str, str]]] = [[] for _ in range(width)]
    nulls = [0] * width
    for line, record in rows:
        if len(record) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(record)}
            )
        for i in range(width):
            raw = record[i] if i < len(record) else ""
            if raw.strip() == "":
                nulls[i] += 1
            else:
                cells[i].append((line, raw, classify_cell(raw)))

    total = len(rows)
    for i, name in enumerate(header):
        counts = Counter(k for _, _, k in cells[i])
        ctype = _column_type(counts)
        matching = [_convert(r, k) for _, r, k in cells[i] if _compatible(k, ctype)]
        if ctype == "float":
            matching = [float(m) for m in matching]
        rate = nulls[i] / total if total else 0.0
        distinct = len({r.strip() for _, r, _ in cells[i]})
        report["columns"].append(
            {
                "index": i,
                "name": name,
                "type": ctype,
                "null_count": nulls[i],
                "null_rate": round(rate, 6),
                "distinct_count": distinct,
                "min": min(matching) if matching else None,
                "max": max(matching) if matching else None,
            }
        )
        if total and rate > null_threshold:
            anomalies["high_null_columns"].append(
                {"index": i, "name": name, "null_rate": round(rate, 6)}
            )
        for line, raw, kind in cells[i]:
            if not _compatible(kind, ctype):
                anomalies["type_drift_rows"].append(
                    {
                        "line": line,
                        "column": name,
                        "index": i,
                        "expected": ctype,
                        "actual": kind,
                    }
                )

    anomalies["type_drift_rows"].sort(key=lambda d: (d["line"], d["index"]))
    report["row_count"] = total
    report["column_count"] = width
    return report
