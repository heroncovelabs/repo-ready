"""Deterministic CSV schema profiler and data-quality anomaly detector."""

from __future__ import annotations

import csv
import io
import math
import re
from datetime import date
from typing import Any

DEFAULT_NULL_TOKENS = ("", "null", "na", "n/a", "none", "nan")
_INT_RE = re.compile(r"^[+-]?\d+$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ORDER = ("int", "float", "bool", "iso_date", "string")


def _classify(value: str) -> str:
    v = value.strip()
    if v.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.match(v):
        return "int"
    if _DATE_RE.match(v):
        try:
            date.fromisoformat(v)
            return "iso_date"
        except ValueError:
            return "string"
    try:
        f = float(v)
    except ValueError:
        return "string"
    if math.isfinite(f) and any(c.isdigit() for c in v) and "_" not in v:
        return "float"
    return "string"


def _column_type(counts: dict[str, int]) -> str:
    merged = {
        "numeric": counts.get("int", 0) + counts.get("float", 0),
        "bool": counts.get("bool", 0),
        "iso_date": counts.get("iso_date", 0),
        "string": counts.get("string", 0),
    }
    best = max(merged.values())
    if best == 0:
        return "string"
    for key in ("numeric", "bool", "iso_date", "string"):
        if merged[key] == best:
            if key == "numeric":
                return "float" if counts.get("float", 0) else "int"
            return key
    return "string"


def _compatible(col_type: str, cell_type: str) -> bool:
    if col_type == "string" or col_type == cell_type:
        return True
    return col_type == "float" and cell_type == "int"


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    null_threshold: float = 0.5,
    null_tokens: tuple[str, ...] = DEFAULT_NULL_TOKENS,
) -> dict[str, Any]:
    """Profile CSV text; return a JSON-serializable report."""
    nulls = {t.lower() for t in null_tokens}
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    issues: list[dict[str, Any]] = []
    cells: list[list[tuple[int, str]]] = []  # per column: (line, value)
    row_count = 0
    prev_line = 0
    for row in reader:
        start = prev_line + 1
        prev_line = reader.line_num
        if not row:
            continue
        if header is None:
            header = row
            cells = [[] for _ in header]
            seen: dict[str, int] = {}
            for name in header:
                seen[name] = seen.get(name, 0) + 1
            for name in sorted(n for n, c in seen.items() if c > 1):
                issues.append(
                    {"type": "duplicate_header", "line": start, "column": name,
                     "count": seen[name]}
                )
            continue
        row_count += 1
        if len(row) != len(header):
            issues.append(
                {"type": "ragged_row", "line": start,
                 "expected": len(header), "actual": len(row)}
            )
        for i in range(len(header)):
            if i < len(row):
                cells[i].append((start, row[i]))
            else:
                cells[i].append((start, ""))

    columns: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    for idx, name in enumerate(header or []):
        values = [(ln, v) for ln, v in cells[idx] if v.strip().lower() not in nulls]
        null_count = row_count - len(values)
        kinds = [(ln, v, _classify(v)) for ln, v in values]
        counts: dict[str, int] = {}
        for _, _, k in kinds:
            counts[k] = counts.get(k, 0) + 1
        ctype = _column_type(counts)
        conforming: list[Any] = []
        for ln, v, k in kinds:
            if not _compatible(ctype, k):
                drift.append(
                    {"type": "type_drift", "line": ln, "column": name,
                     "value": v, "expected": ctype, "actual": k}
                )
                continue
            s = v.strip()
            if ctype == "int":
                conforming.append(int(s))
            elif ctype == "float":
                conforming.append(float(s))
            elif ctype == "iso_date":
                conforming.append(s)
            elif ctype == "string":
                conforming.append(v)
        rate = (null_count / row_count) if row_count else 0.0
        columns.append(
            {
                "index": idx,
                "name": name,
                "type": ctype,
                "null_count": null_count,
                "null_rate": round(rate, 6),
                "distinct_count": len({v for _, v in values}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )
        if row_count and rate >= null_threshold:
            issues.append(
                {"type": "high_null_column", "line": None, "column": name,
                 "null_rate": round(rate, 6)}
            )
    issues.extend(drift)
    issues.sort(
        key=lambda x: (x["line"] is None, x["line"] or 0, x["type"], str(x.get("column", "")))
    )
    return {"row_count": row_count, "column_count": len(columns),
            "columns": columns, "issues": issues}
