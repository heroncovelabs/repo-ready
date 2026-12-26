"""Deterministic CSV schema profiler and data-quality anomaly detector.

``profile_csv`` infers per-column types (``int``, ``float``, ``bool``,
``iso_date``, ``string``), null rates, distinct counts and min/max bounds, and
reports ragged rows, duplicate header names, high-null columns and type-drift
rows with exact 1-based line numbers.  Only the standard library is used and
the report is JSON-serializable and ordered by column position.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date, datetime
from typing import Any

DEFAULT_HIGH_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "null", "none", "nan", "n/a", "na"})
_TRUE = frozenset({"true", "yes"})
_FALSE = frozenset({"false", "no"})
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2})?$")
_CANDIDATE_DELIMITERS = (",", ";", "\t", "|")


def is_null(value: str) -> bool:
    """Return True when ``value`` is an empty or conventional null token."""
    return value.strip().lower() in NULL_TOKENS


def classify_value(value: str) -> str:
    """Return the type name of one non-null cell."""
    text = value.strip()
    low = text.lower()
    if low in _TRUE or low in _FALSE:
        return "bool"
    if _INT_RE.match(text):
        return "int"
    if _FLOAT_RE.match(text):
        return "float"
    if _is_iso(text):
        return "iso_date"
    return "string"


def _is_iso(text: str) -> bool:
    try:
        if _DATE_RE.match(text):
            date.fromisoformat(text)
            return True
        if _DATETIME_RE.match(text):
            datetime.fromisoformat(text.replace("Z", "+00:00"))
            return True
    except ValueError:
        return False
    return False


def detect_delimiter(text: str) -> str:
    """Pick the delimiter that is most consistent on the first lines."""
    lines = [line for line in text.splitlines() if line.strip()][:20]
    best, best_score = ",", (0, 0)
    for delim in _CANDIDATE_DELIMITERS:
        counts = [len(next(csv.reader([line], delimiter=delim))) - 1 for line in lines]
        if not counts or counts[0] == 0:
            continue
        score = (sum(1 for c in counts if c == counts[0]), counts[0])
        if score > best_score:
            best, best_score = delim, score
    return best


def _combine(types: set[str]) -> str:
    if not types:
        return "string"
    if len(types) == 1:
        return next(iter(types))
    if types == {"int", "float"}:
        return "float"
    return "string"


def _bounds(values: list[str], kind: str) -> tuple[Any, Any]:
    if not values:
        return None, None
    if kind == "int":
        nums = [int(v.strip()) for v in values]
        return min(nums), max(nums)
    if kind == "float":
        nums = [float(v.strip()) for v in values]
        return min(nums), max(nums)
    if kind == "bool":
        return None, None
    stripped = [v.strip() for v in values]
    return min(stripped), max(stripped)


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if text.startswith("\ufeff"):
        text = text[1:]
    delim = delimiter if delimiter is not None else detect_delimiter(text)

    header: list[str] | None = None
    header_line = 0
    rows: list[tuple[int, list[str]]] = []
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
    start = 1
    for record in reader:
        line = start
        start = reader.line_num + 1
        if not record:
            continue  # blank line
        if header is None:
            header, header_line = record, line
        else:
            rows.append((line, record))

    if header is None:
        return {
            "delimiter": delim,
            "header_line": None,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": [],
        }

    anomalies: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for idx, name in enumerate(header):
        if name in seen:
            anomalies.append(
                {
                    "type": "duplicate_header",
                    "line": header_line,
                    "column": idx,
                    "name": name,
                    "first_index": seen[name],
                }
            )
        else:
            seen[name] = idx

    width = len(header)
    cells: list[list[tuple[int, str]]] = [[] for _ in range(width)]
    for line, record in rows:
        if len(record) != width:
            anomalies.append(
                {"type": "ragged_row", "line": line, "expected": width, "actual": len(record)}
            )
        for idx in range(min(width, len(record))):
            cells[idx].append((line, record[idx]))

    columns: list[dict[str, Any]] = []
    total = len(rows)
    for idx, name in enumerate(header):
        non_null = [(ln, v) for ln, v in cells[idx] if not is_null(v)]
        kinds = [classify_value(v) for _, v in non_null]
        counts: dict[str, int] = {}
        for kind in kinds:
            counts[kind] = counts.get(kind, 0) + 1
        inferred = _combine(set(counts))
        # Cells missing from short ragged rows count as nulls.
        null_count = total - len(non_null)
        null_rate = round(null_count / total, 6) if total else 0.0
        values = [v for _, v in non_null]
        lo, hi = _bounds(values, inferred)
        columns.append(
            {
                "index": idx,
                "name": name,
                "type": inferred,
                "type_counts": {k: counts[k] for k in sorted(counts)},
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({v.strip() for v in values}),
                "min": lo,
                "max": hi,
            }
        )
        if total and null_rate > high_null_threshold:
            anomalies.append(
                {"type": "high_null", "column": idx, "name": name, "null_rate": null_rate}
            )
        if counts:
            majority = max(sorted(counts), key=lambda k: counts[k])
            for (ln, _), kind in zip(non_null, kinds):
                if kind == majority or {kind, majority} == {"int", "float"}:
                    continue
                anomalies.append(
                    {
                        "type": "type_drift",
                        "line": ln,
                        "column": idx,
                        "name": name,
                        "expected": majority,
                        "actual": kind,
                    }
                )

    anomalies.sort(key=lambda a: (a.get("line") or 0, a.get("column", -1), a["type"]))
    return {
        "delimiter": delim,
        "header_line": header_line,
        "row_count": total,
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }
