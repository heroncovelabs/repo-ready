"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV text and returns a JSON-serializable report with the
detected dialect, per-column profiles (inferred type, null rate, distinct
count, min/max) in column order, and anomalies with exact 1-based line
numbers: ragged rows, duplicate header names, high-null columns and type-drift
rows.  Only the standard library is used.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import date, datetime

__all__ = [
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "NULL_TOKENS",
    "detect_delimiter",
    "infer_value_type",
    "profile_csv",
    "profile_csv_json",
]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "null", "none", "nan", "n/a", "na"})
_CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
_BOOL_TOKENS = {"true": True, "false": False}
_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")


def detect_delimiter(text: str) -> str:
    """Pick the most consistent candidate delimiter; default ``,``."""
    lines = [ln for ln in text.splitlines() if ln.strip()][:20]
    best, best_score = ",", (0, 0)
    for delim in _CANDIDATE_DELIMITERS:
        counts = [ln.count(delim) for ln in lines]
        if not counts or counts[0] == 0:
            continue
        score = (sum(1 for c in counts if c == counts[0]), counts[0])
        if score > best_score:
            best, best_score = delim, score
    return best


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def _parse_date(v: str):
    try:
        if len(v) == 10:
            d = date.fromisoformat(v)
            return datetime(d.year, d.month, d.day)
        if len(v) > 10 and v[10] in "T ":
            return datetime.fromisoformat(v.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None
    return None


def infer_value_type(value: str) -> str:
    """Classify one non-null cell as int, float, bool, iso_date or string."""
    v = value.strip()
    if v.lower() in _BOOL_TOKENS:
        return "bool"
    try:
        int(v)
        return "int"
    except ValueError:
        pass
    try:
        f = float(v)
        if f == f and f not in (float("inf"), float("-inf")):
            return "float"
    except ValueError:
        pass
    if _parse_date(v) is not None:
        return "iso_date"
    return "string"


def _sort_key(col_type: str, v: str):
    s = v.strip()
    if col_type == "int":
        return int(s)
    if col_type == "float":
        return float(s)
    if col_type == "bool":
        return _BOOL_TOKENS[s.lower()]
    if col_type == "iso_date":
        return _parse_date(s)
    return s


def _resolve_type(counts: dict) -> str:
    """Dominant type; int+float mix widens to float; ties break by fixed order."""
    if not counts:
        return "string"
    if set(counts) <= {"int", "float"}:
        return "float" if "float" in counts else "int"
    return max(_TYPE_ORDER, key=lambda t: (counts.get(t, 0), -_TYPE_ORDER.index(t)))


def _compatible(col_type: str, cell_type: str) -> bool:
    if col_type == "float":
        return cell_type in ("int", "float")
    return col_type == cell_type


def _read_records(text: str, delim: str) -> list[tuple[int, list[str]]]:
    """Return (1-based starting line, fields) for each non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
    records = []
    prev_end = 0
    for row in reader:
        end = reader.line_num
        if row:
            records.append((prev_end + 1, row))
        prev_end = end
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable dict."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if text.startswith("\ufeff"):
        text = text[1:]
    delim = delimiter if delimiter is not None else detect_delimiter(text)
    anomalies: dict = {
        "duplicate_headers": [],
        "ragged_rows": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    report: dict = {
        "dialect": {"delimiter": delim, "quotechar": '"'},
        "header": [],
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    records = _read_records(text, delim)
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)

    seen: dict[str, list[int]] = {}
    for idx, name in enumerate(header):
        seen.setdefault(name, []).append(idx)
    anomalies["duplicate_headers"] = [
        {"name": n, "columns": idxs, "line": header_line}
        for n, idxs in seen.items()
        if len(idxs) > 1
    ]

    for line, row in rows:
        if len(row) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(row)}
            )

    total = len(rows)
    cols = []
    for i in range(width):
        non_null = [(ln, row[i]) for ln, row in rows if i < len(row) and not _is_null(row[i])]
        typed = [(ln, v, infer_value_type(v)) for ln, v in non_null]
        counts: dict[str, int] = {}
        for _, _, t in typed:
            counts[t] = counts.get(t, 0) + 1
        col_type = _resolve_type(counts)
        usable = [v for _, v, t in typed if _compatible(col_type, t)]
        mn = mx = None
        if usable:
            mn = min(usable, key=lambda v: _sort_key(col_type, v)).strip()
            mx = max(usable, key=lambda v: _sort_key(col_type, v)).strip()
        null_count = total - len(non_null)
        null_rate = round(null_count / total, 6) if total else 0.0
        cols.append(
            {
                "index": i,
                "name": header[i],
                "type": col_type,
                "row_count": total,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({v.strip() for _, v in non_null}),
                "min": mn,
                "max": mx,
            }
        )
        for ln, v, t in typed:
            if not _compatible(col_type, t):
                anomalies["type_drift"].append(
                    {
                        "line": ln,
                        "column": i,
                        "name": header[i],
                        "value": v,
                        "expected": col_type,
                        "actual": t,
                    }
                )
        if total and null_rate > high_null_threshold:
            anomalies["high_null_columns"].append(
                {"column": i, "name": header[i], "null_rate": null_rate}
            )

    anomalies["type_drift"].sort(key=lambda a: (a["line"], a["column"]))
    report["header"] = list(header)
    report["row_count"] = total
    report["column_count"] = width
    report["columns"] = cols
    return report


def profile_csv_json(text: str, **kwargs) -> str:
    """Return ``profile_csv`` output as canonical (sorted-key) JSON text."""
    return json.dumps(profile_csv(text, **kwargs), sort_keys=True, indent=2)
