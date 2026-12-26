"""Deterministic CSV schema profiler and data-quality anomaly detector."""

from __future__ import annotations

import csv
import datetime as _dt
import io
import json
from typing import Any

TYPES = ("int", "float", "bool", "iso_date", "string")
_BOOLS = {"true", "false"}
_NULLS = {"", "null", "none", "na", "n/a", "nan"}


def is_null(value: str) -> bool:
    return value.strip().lower() in _NULLS


def classify(value: str) -> str:
    """Return the type of a single non-null cell."""
    v = value.strip()
    if v.lower() in _BOOLS:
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
    if len(v) == 10:
        try:
            _dt.date.fromisoformat(v)
            return "iso_date"
        except ValueError:
            pass
    return "string"


def _unify(types: set[str]) -> str:
    if not types:
        return "string"
    if len(types) == 1:
        return next(iter(types))
    if types <= {"int", "float"}:
        return "float"
    return "string"


def sniff_dialect(text: str) -> dict[str, Any]:
    """Detect the delimiter among common candidates, deterministically."""
    sample = [ln for ln in text.splitlines()[:20] if ln]
    best, best_score = ",", 0
    for delim in (",", ";", "\t", "|"):
        counts = [len(next(csv.reader([ln], delimiter=delim))) for ln in sample]
        if not counts:
            continue
        mode = max(set(counts), key=lambda c: (counts.count(c), c))
        score = (mode - 1) * counts.count(mode)
        if score > best_score:
            best, best_score = delim, score
    return {"delimiter": best, "quotechar": '"'}


def profile_csv(
    text: str, delimiter: str | None = None, high_null_threshold: float = 0.5
) -> dict[str, Any]:
    """Profile CSV text and return a JSON-serializable report."""
    dialect = {"delimiter": delimiter or sniff_dialect(text)["delimiter"], "quotechar": '"'}
    anomalies: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "dialect": dialect,
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    if not text.strip():
        return report
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=dialect["delimiter"])
    header: list[str] | None = None
    header_line = 0
    rows: list[tuple[int, list[str]]] = []
    for row in reader:
        if not row:
            continue
        if header is None:
            header, header_line = row, reader.line_num
        else:
            rows.append((reader.line_num, row))
    if header is None:
        return report
    report["header"] = list(header)
    seen: set[str] = set()
    for idx, name in enumerate(header):
        if name in seen:
            anomalies.append(
                {"type": "duplicate_header", "line": header_line, "column": name, "index": idx}
            )
        seen.add(name)
    width = len(header)
    cells: list[list[tuple[int, str]]] = [[] for _ in range(width)]
    for line, row in rows:
        if len(row) != width:
            anomalies.append(
                {"type": "ragged_row", "line": line, "expected": width, "actual": len(row)}
            )
        for i in range(min(width, len(row))):
            cells[i].append((line, row[i]))
    total = len(rows)
    report["row_count"] = total
    for i, name in enumerate(header):
        nonnull = [(ln, v.strip()) for ln, v in cells[i] if not is_null(v)]
        kinds = [(ln, v, classify(v)) for ln, v in nonnull]
        counts: dict[str, int] = {}
        for _, _, t in kinds:
            counts[t] = counts.get(t, 0) + 1
        typ = _unify(set(counts))
        if len(counts) > 1:
            if typ == "float":
                target = "float"
            else:
                target = max(counts, key=lambda t: (counts[t], -TYPES.index(t)))
            for ln, _, t in kinds:
                if t != target and not (target == "float" and t == "int"):
                    anomalies.append(
                        {
                            "type": "type_drift",
                            "line": ln,
                            "column": name,
                            "index": i,
                            "expected": target,
                            "actual": t,
                        }
                    )
        null_count = total - len(nonnull)
        null_rate = round(null_count / total, 6) if total else 0.0
        if total and null_rate >= high_null_threshold:
            anomalies.append(
                {"type": "high_null", "column": name, "index": i, "null_rate": null_rate}
            )
        lo: Any = None
        hi: Any = None
        if nonnull:
            if typ == "int":
                nums: list[Any] = [int(v) for _, v in nonnull]
            elif typ == "float":
                nums = [float(v) for _, v, t in kinds if t in ("int", "float")]
            elif typ == "bool":
                nums = [v.lower() for _, v in nonnull]
            else:
                nums = [v for _, v in nonnull]
            lo, hi = min(nums), max(nums)
        if typ == "bool":
            distinct = len({v.lower() for _, v in nonnull})
        else:
            distinct = len({v for _, v in nonnull})
        report["columns"].append(
            {
                "index": i,
                "name": name,
                "type": typ,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": distinct,
                "min": lo,
                "max": hi,
            }
        )
    anomalies.sort(key=lambda a: (a.get("line", 0), a["type"], a.get("index", -1)))
    return report


def profile_to_json(text: str, **kwargs: Any) -> str:
    return json.dumps(profile_csv(text, **kwargs), sort_keys=True, indent=2)
