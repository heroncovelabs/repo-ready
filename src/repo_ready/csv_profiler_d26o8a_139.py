"""Deterministic CSV schema profiler and data-quality anomaly detector.

Uses only the stdlib ``csv`` module.  Line numbers are 1-based physical lines
(the first line of a record that spans several lines).  Ragged rows (cell
count differs from the header) are reported and excluded from column stats.
Null values are empty or whitespace-only cells.  A column's type is its most
common non-null value type (ties follow the order int, float, bool,
iso_date, string); ints count as floats when floats are present.  Rows whose
value type differs from the column type are ``type_drift`` anomalies.
"""

import csv
import datetime
import io
import json
import re
from typing import Any, Dict, List, Optional

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
_INT = re.compile(r"^[+-]?\d+$")
_FLOAT = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_BOOLS = {"true": True, "false": False}


def _is_null(v: str) -> bool:
    return v.strip() == ""


def _is_iso_date(s: str) -> bool:
    try:
        if len(s) == 10:
            datetime.date.fromisoformat(s)
        else:
            datetime.datetime.fromisoformat(s)
    except ValueError:
        return False
    return bool(re.match(r"^\d{4}-\d{2}-\d{2}", s))


def infer_value_type(value: str) -> str:
    """Return the type name of a single non-null cell."""
    s = value.strip()
    if _INT.match(s):
        return "int"
    if _FLOAT.match(s):
        return "float"
    if s.lower() in _BOOLS:
        return "bool"
    if _is_iso_date(s):
        return "iso_date"
    return "string"


def _sort_key(t: str, v: str) -> Any:
    s = v.strip()
    if t == "int":
        return int(s)
    if t == "float":
        return float(s)
    return s


def _bound(x: Any) -> Any:
    return x


def profile_csv(
    text: str, delimiter: str = ",", high_null_threshold: float = 0.5
) -> Dict[str, Any]:
    """Profile CSV text and return a JSON-serializable report."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: Optional[List[str]] = None
    rows = []  # (line, cells)
    prev = 0
    for rec in reader:
        start = prev + 1
        prev = reader.line_num
        if not rec:
            continue  # blank line
        if header is None:
            header = rec
            continue
        rows.append((start, rec))

    anomalies: List[Dict[str, Any]] = []
    if header is None:
        return {
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": [],
        }

    seen: Dict[str, int] = {}
    for i, name in enumerate(header):
        if name in seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": 1,
                    "column": name,
                    "column_index": i,
                    "first_index": seen[name],
                }
            )
        else:
            seen[name] = i

    n = len(header)
    good = []
    for line, rec in rows:
        if len(rec) != n:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": n,
                    "actual": len(rec),
                }
            )
        else:
            good.append((line, rec))

    columns = []
    for i, name in enumerate(header):
        cells = [(line, rec[i]) for line, rec in good]
        nonnull = [(ln, v, infer_value_type(v)) for ln, v in cells if not _is_null(v)]
        counts = {t: 0 for t in TYPE_ORDER}
        for _, _, t in nonnull:
            counts[t] += 1
        if nonnull:
            ctype = max(TYPE_ORDER, key=lambda t: (counts[t], -TYPE_ORDER.index(t)))
            if ctype in ("int", "float") and counts["int"] + counts["float"] > 0:
                ctype = "float" if counts["float"] else "int"
                num = counts["int"] + counts["float"]
                if num < max(counts[t] for t in ("bool", "iso_date", "string")):
                    ctype = max(
                        ("bool", "iso_date", "string"), key=lambda t: counts[t]
                    )
        else:
            ctype = "string"
        total = len(cells)
        nulls = total - len(nonnull)
        null_rate = round(nulls / total, 6) if total else 0.0
        drift = []
        for ln, v, t in nonnull:
            ok = t == ctype or (ctype == "float" and t == "int")
            if not ok:
                drift.append(ln)
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": ln,
                        "column": name,
                        "column_index": i,
                        "expected": ctype,
                        "actual": t,
                    }
                )
        mn = mx = None
        comparable = [
            (_sort_key(t, v), v.strip())
            for _, v, t in nonnull
            if t == ctype or (ctype == "float" and t == "int")
        ]
        if comparable:
            mn = min(comparable, key=lambda p: p[0])[1]
            mx = max(comparable, key=lambda p: p[0])[1]
        high = bool(total) and null_rate >= high_null_threshold and nulls > 0
        if high:
            anomalies.append(
                {
                    "kind": "high_null",
                    "line": None,
                    "column": name,
                    "column_index": i,
                    "null_rate": null_rate,
                }
            )
        columns.append(
            {
                "index": i,
                "name": name,
                "type": ctype,
                "null_count": nulls,
                "null_rate": null_rate,
                "distinct_count": len({v.strip() for _, v, _ in nonnull}),
                "min": mn,
                "max": mx,
                "drift_lines": drift,
            }
        )

    anomalies.sort(
        key=lambda a: (
            a["line"] if a["line"] is not None else 0,
            a["kind"],
            a.get("column_index", -1),
        )
    )
    return {
        "row_count": len(rows),
        "column_count": n,
        "columns": columns,
        "anomalies": anomalies,
    }


def profile_csv_json(text: str, **kwargs: Any) -> str:
    """Return the profile as deterministic JSON text."""
    return json.dumps(profile_csv(text, **kwargs), sort_keys=True, indent=2)
