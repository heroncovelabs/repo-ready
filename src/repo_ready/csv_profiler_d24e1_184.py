"""Deterministic CSV schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib :mod:`csv` module and returns
a JSON-serializable report: per-column inferred type (``int``, ``float``,
``bool``, ``iso_date`` or ``string``), null rate, distinct count and min/max
bounds, plus anomalies (ragged rows, duplicate headers, high-null columns and
type-drift rows) carrying exact 1-based physical line numbers.  Columns are
reported in header order, so identical input gives identical output.
"""

from __future__ import annotations

import csv
import datetime
import io
from typing import Any

__all__ = [
    "HIGH_NULL_THRESHOLD",
    "NULL_TOKENS",
    "infer_cell_type",
    "profile_csv",
]

HIGH_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "null", "none", "nan", "n/a", "na"})
_BOOL_TOKENS = frozenset({"true", "false"})
_NUMERIC = ("int", "float")


def infer_cell_type(value: str) -> str | None:
    """Return the type of one cell, or ``None`` for a null cell."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if text.lower() in _BOOL_TOKENS:
        return "bool"
    try:
        int(text)
        return "int"
    except ValueError:
        pass
    try:
        number = float(text)
        if number == number and number not in (float("inf"), float("-inf")):
            return "float"
    except ValueError:
        pass
    if len(text) == 10:
        try:
            datetime.date.fromisoformat(text)
            return "iso_date"
        except ValueError:
            pass
    return "string"


def _column_type(types: set[str]) -> str:
    if not types:
        return "string"
    if len(types) == 1:
        return next(iter(types))
    if types <= set(_NUMERIC):
        return "float"
    return "string"


def _convert(value: str, kind: str) -> Any:
    text = value.strip()
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    return text.lower() == "true"


def _empty_report(delimiter: str | None) -> dict[str, Any]:
    return {
        "delimiter": delimiter,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": {
            "duplicate_headers": [],
            "ragged_rows": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The first record is the header.  Line numbers are 1-based physical lines
    of the input (a quoted multi-line field advances the count).  Blank lines
    are skipped.  A ragged row has a cell count different from the header and
    is excluded from column statistics.  Type drift is reported for a cell
    whose type differs from its column's dominant type (ties break by type
    name); int/float mixes are not drift.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if text.startswith("\ufeff"):
        text = text[1:]
    if not text.strip():
        return _empty_report(delimiter)
    if delimiter is None:
        delimiter = _sniff_delimiter(text)

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    start = 1
    for row in reader:
        if row:
            records.append((start, row))
        start = reader.line_num + 1
    if not records:
        return _empty_report(delimiter)

    header_line, header = records[0]
    width = len(header)
    names = [h.strip() for h in header]

    seen: dict[str, list[int]] = {}
    for idx, name in enumerate(names):
        seen.setdefault(name, []).append(idx)
    duplicates = [
        {"name": name, "columns": [i + 1 for i in idxs], "line": header_line}
        for name, idxs in seen.items()
        if len(idxs) > 1
    ]

    ragged: list[dict[str, Any]] = []
    good: list[tuple[int, list[str]]] = []
    for line, row in records[1:]:
        if len(row) != width:
            ragged.append({"line": line, "expected": width, "actual": len(row)})
        else:
            good.append((line, row))

    columns: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    total = len(good)
    for idx in range(width):
        typed = [(line, row[idx], infer_cell_type(row[idx])) for line, row in good]
        non_null = [(line, v, t) for line, v, t in typed if t is not None]
        counts: dict[str, int] = {}
        for _, _, t in non_null:
            counts[t] = counts.get(t, 0) + 1
        kind = _column_type(set(counts))
        null_count = total - len(non_null)
        null_rate = round(null_count / total, 6) if total else 0.0

        if counts:
            dominant = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            for line, v, t in non_null:
                if t == dominant or (dominant in _NUMERIC and t in _NUMERIC):
                    continue
                drift.append(
                    {
                        "line": line,
                        "column": idx + 1,
                        "name": names[idx],
                        "expected": dominant,
                        "actual": t,
                        "value": v,
                    }
                )

        minimum: Any = None
        maximum: Any = None
        if non_null:
            if kind in ("int", "float", "bool"):
                nums = [_convert(v, t) for _, v, t in non_null]
                minimum, maximum = min(nums), max(nums)
            else:
                vals = [v.strip() for _, v, _ in non_null]
                minimum, maximum = min(vals), max(vals)
        columns.append(
            {
                "index": idx + 1,
                "name": names[idx],
                "type": kind,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({v.strip() for _, v, _ in non_null}),
                "min": minimum,
                "max": maximum,
            }
        )
        if total and null_rate > high_null_threshold:
            high_null.append(
                {"column": idx + 1, "name": names[idx], "null_rate": null_rate}
            )

    drift.sort(key=lambda d: (d["line"], d["column"]))
    return {
        "delimiter": delimiter,
        "row_count": len(records) - 1,
        "column_count": width,
        "columns": columns,
        "anomalies": {
            "duplicate_headers": duplicates,
            "ragged_rows": ragged,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
