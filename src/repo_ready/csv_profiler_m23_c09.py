"""Deterministic CSV schema profiler and data-quality anomaly detector."""

from __future__ import annotations

import csv
import datetime as _dt
import io
import json
import re
from typing import Any

NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})
BOOL_TOKENS = frozenset({"true", "false"})
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$")
_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")


def is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def classify_value(value: str) -> str:
    """Classify a non-null cell as int, float, bool, iso_date or string."""
    text = value.strip()
    if text.lower() in BOOL_TOKENS:
        return "bool"
    if _INT_RE.match(text):
        return "int"
    if _FLOAT_RE.match(text):
        return "float"
    if _DATE_RE.match(text):
        try:
            _dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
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
    if kind == "iso_date":
        return text
    return value


def _compatible(column_type: str, value_type: str) -> bool:
    return column_type == value_type or (column_type == "float" and value_type == "int")


def _resolve_type(counts: dict[str, int]) -> str:
    present = {k: v for k, v in counts.items() if v}
    if not present:
        return "string"
    if len(present) == 1:
        return next(iter(present))
    if set(present) == {"int", "float"}:
        return "float"
    merged = dict(present)
    if "int" in merged and "float" in merged:
        merged["float"] += merged.pop("int")
    best = max(merged.values())
    winners = [k for k in _TYPE_ORDER if merged.get(k) == best]
    return winners[0] if len(winners) == 1 else "string"


def sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:20])
    best, best_count = ",", 0
    for cand in (",", ";", "\t", "|"):
        n = sample.count(cand)
        if n > best_count:
            best, best_count = cand, n
    return best


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV text. Returns a JSON-serializable, deterministic report.

    Line numbers are 1-based physical line numbers of the record's last line.
    """
    if delimiter is None:
        delimiter = sniff_delimiter(text)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    header_line = 0
    rows: list[tuple[int, list[str]]] = []
    ragged: list[dict[str, Any]] = []
    for record in reader:
        if not record:
            continue
        line = reader.line_num
        if header is None:
            header, header_line = record, line
            continue
        if len(record) != len(header):
            ragged.append({"line": line, "expected": len(header), "actual": len(record)})
        rows.append((line, record))

    report: dict[str, Any] = {
        "delimiter": delimiter,
        "header_line": header_line if header is not None else None,
        "row_count": len(rows),
        "column_count": len(header) if header else 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if header is None:
        return report

    seen: dict[str, list[int]] = {}
    for idx, name in enumerate(header):
        seen.setdefault(name, []).append(idx)
    report["anomalies"]["duplicate_headers"] = [
        {"name": n, "indexes": ix, "line": header_line}
        for n, ix in seen.items()
        if len(ix) > 1
    ]

    for idx, name in enumerate(header):
        cells: list[tuple[int, str, str]] = []  # line, value, type
        nulls = 0
        for line, rec in rows:
            if idx >= len(rec) or is_null(rec[idx]):
                nulls += 1
                continue
            cells.append((line, rec[idx], classify_value(rec[idx])))
        counts = {t: 0 for t in _TYPE_ORDER}
        for _, _, t in cells:
            counts[t] += 1
        col_type = _resolve_type(counts) if cells else "string"
        distinct = {v.strip() for _, v, _ in cells}
        total = len(rows)
        null_rate = round(nulls / total, 6) if total else 0.0

        lo = hi = None
        if cells and col_type != "string":
            vals = [_convert(v, t) for _, v, t in cells if _compatible(col_type, t)]
            if vals:
                lo, hi = min(vals), max(vals)
        elif cells:
            vals = sorted(distinct)
            lo, hi = vals[0], vals[-1]

        report["columns"].append(
            {
                "index": idx,
                "name": name,
                "type": col_type,
                "null_count": nulls,
                "null_rate": null_rate,
                "distinct_count": len(distinct),
                "min": lo,
                "max": hi,
            }
        )
        if total and null_rate >= high_null_threshold:
            report["anomalies"]["high_null_columns"].append(
                {"index": idx, "name": name, "null_rate": null_rate}
            )
        if col_type != "string":
            for line, value, t in cells:
                if not _compatible(col_type, t):
                    report["anomalies"]["type_drift"].append(
                        {
                            "line": line,
                            "column_index": idx,
                            "column": name,
                            "expected": col_type,
                            "actual": t,
                            "value": value,
                        }
                    )
    report["anomalies"]["type_drift"].sort(key=lambda d: (d["line"], d["column_index"]))
    return report


def profile_csv_json(text: str, **kwargs: Any) -> str:
    return json.dumps(profile_csv(text, **kwargs), sort_keys=True, indent=2)
