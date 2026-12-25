"""Deterministic CSV schema profiler and data-quality anomaly detector."""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import date, datetime
from typing import Any

HIGH_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "null", "none", "nan", "na", "n/a"})
BOOL_TOKENS = frozenset({"true", "false"})
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")


def is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def _is_iso_date(text: str) -> bool:
    if len(text) < 10 or text[4] != "-":
        return False
    try:
        if len(text) == 10:
            date.fromisoformat(text)
        else:
            datetime.fromisoformat(text)
    except ValueError:
        return False
    return True


def infer_value_type(value: str) -> str:
    text = value.strip()
    if _INT_RE.match(text):
        return "int"
    if _FLOAT_RE.match(text):
        return "float"
    if text.lower() in BOOL_TOKENS:
        return "bool"
    if _is_iso_date(text):
        return "iso_date"
    return "string"


def _column_type(kinds: set[str]) -> str:
    if not kinds:
        return "string"
    if len(kinds) == 1:
        return next(iter(kinds))
    if kinds == {"int", "float"}:
        return "float"
    return "string"


def _sniff_delimiter(text: str) -> str:
    first = text.lstrip("\r\n").split("\n", 1)[0]
    best, best_n = ",", 0
    for cand in (",", ";", "\t", "|"):
        n = first.count(cand)
        if n > best_n:
            best, best_n = cand, n
    return best


def profile_csv(
    text: str,
    *,
    high_null_threshold: float = HIGH_NULL_THRESHOLD,
    delimiter: str | None = None,
) -> dict[str, Any]:
    """Profile CSV text and return a JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    report: dict[str, Any] = {
        "delimiter": delimiter,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": [],
    }
    anomalies: list[dict[str, Any]] = []
    if not text.strip():
        return report

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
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
    ncols = len(header)

    seen: dict[str, int] = {}
    for idx, name in enumerate(header):
        if name in seen:
            anomalies.append(
                {
                    "type": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "index": idx,
                    "first_index": seen[name],
                }
            )
        else:
            seen[name] = idx

    cells: list[list[tuple[int, str]]] = [[] for _ in range(ncols)]
    for line, row in rows:
        if len(row) != ncols:
            anomalies.append(
                {
                    "type": "ragged_row",
                    "line": line,
                    "expected": ncols,
                    "actual": len(row),
                }
            )
        for i in range(ncols):
            cells[i].append((line, row[i] if i < len(row) else ""))

    total = len(rows)
    columns: list[dict[str, Any]] = []
    for i, name in enumerate(header):
        nonnull = [(ln, v.strip()) for ln, v in cells[i] if not is_null(v)]
        kinds = [(ln, v, infer_value_type(v)) for ln, v in nonnull]
        ctype = _column_type({k for _, _, k in kinds})
        nulls = total - len(nonnull)
        null_rate = round(nulls / total, 6) if total else 0.0
        minimum: Any = None
        maximum: Any = None
        if nonnull:
            vals = [v for _, v in nonnull]
            if ctype == "int":
                nums: list[Any] = [int(v) for v in vals]
            elif ctype == "float":
                nums = [float(v) for v in vals]
            elif ctype == "bool":
                nums = [v.lower() == "true" for v in vals]
            else:
                nums = vals
            minimum, maximum = min(nums), max(nums)
        columns.append(
            {
                "index": i,
                "name": name,
                "type": ctype,
                "null_count": nulls,
                "null_rate": null_rate,
                "distinct_count": len({v for _, v in nonnull}),
                "min": minimum,
                "max": maximum,
            }
        )
        if total and null_rate > high_null_threshold:
            anomalies.append(
                {
                    "type": "high_null_column",
                    "column": name,
                    "index": i,
                    "null_rate": null_rate,
                }
            )
        counts: dict[str, int] = {}
        for _, _, k in kinds:
            counts[k] = counts.get(k, 0) + 1
        if len(counts) > 1:
            dominant = max(
                _TYPE_ORDER, key=lambda k: (counts.get(k, 0), -_TYPE_ORDER.index(k))
            )
            allowed = {dominant}
            if set(counts) == {"int", "float"}:
                continue
            for ln, v, k in kinds:
                if k not in allowed:
                    anomalies.append(
                        {
                            "type": "type_drift",
                            "line": ln,
                            "column": name,
                            "index": i,
                            "expected": dominant,
                            "actual": k,
                            "value": v,
                        }
                    )

    anomalies.sort(key=lambda a: (a.get("line", 0), a.get("index", -1), a["type"]))
    report["row_count"] = total
    report["column_count"] = ncols
    report["columns"] = columns
    report["anomalies"] = anomalies
    return report


def profile_to_json(text: str, **kwargs: Any) -> str:
    return json.dumps(profile_csv(text, **kwargs), sort_keys=True, indent=2)
