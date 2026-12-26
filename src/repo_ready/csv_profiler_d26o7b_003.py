"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV *text* and returns a JSON-serializable report:

* ``dialect`` - the delimiter used (explicit, or chosen by
  :func:`detect_delimiter` from a fixed candidate list) and the quote char.
* ``columns`` - one entry per header column, in header order, with an
  inferred type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  null count/rate, distinct count and min/max bounds.
* ``ragged_rows`` - data rows whose field count differs from the header.
* ``duplicate_headers`` - header names that occur more than once.
* ``high_null_columns`` - columns whose null rate exceeds the threshold.
* ``type_drift`` - non-null cells whose type differs from the column's
  dominant type, each with its 1-based physical line number.

Column typing rules:

* A cell is null when it is empty after stripping whitespace.
* ``bool`` is ``true``/``false`` (case-insensitive); ``int`` is a signed
  decimal integer; ``float`` is a signed decimal number with a fraction or
  exponent (``int`` cells count as ``float`` once the column holds a float);
  ``iso_date`` is a valid ``YYYY-MM-DD`` date; anything else is ``string``.
* The dominant type is the most common type among the column's non-null
  cells. Ties go to the type seen first in the column.
* Every other non-null cell is type drift.
* A column with only null cells is reported as ``string``.

Only the standard library is used, and identical input always produces an
identical report.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import re
from typing import Any

__all__ = [
    "DEFAULT_DELIMITER_CANDIDATES",
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "detect_delimiter",
    "infer_cell_type",
    "profile_csv",
]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5
DEFAULT_DELIMITER_CANDIDATES = (",", ";", "\t", "|")

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TYPE_ORDER = ("bool", "int", "float", "iso_date", "string")


def detect_delimiter(text: str, candidates: tuple[str, ...] = DEFAULT_DELIMITER_CANDIDATES) -> str:
    """Pick the candidate delimiter that splits the header line into the most fields.

    Ties go to the candidate listed first. If no candidate yields more than one
    field, ``","`` is returned.
    """
    header = _first_line(text)
    best, best_count = ",", 1
    for candidate in candidates:
        fields = next(csv.reader([header], delimiter=candidate), [])
        if len(fields) > best_count:
            best, best_count = candidate, len(fields)
    return best


def infer_cell_type(value: str) -> str | None:
    """Return the type name of one cell, or ``None`` for a null (blank) cell."""
    v = value.strip()
    if not v:
        return None
    if v.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.match(v):
        return "int"
    if _FLOAT_RE.match(v):
        return "float"
    if _DATE_RE.match(v):
        try:
            _dt.date.fromisoformat(v)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first record is the header. Fully blank physical lines are skipped and
    are not counted as rows. ``high_null_threshold`` is compared strictly
    (``null_rate > threshold``) and is ignored when there are no data rows.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if text.startswith("\ufeff"):
        text = text[1:]
    if delimiter is None:
        delimiter = detect_delimiter(text)
    dialect = {"delimiter": delimiter, "quotechar": '"'}

    records = _records(text, delimiter)
    if not records:
        return _empty_report(dialect)

    _, header = records[0]
    names = [h.strip() for h in header]
    width = len(names)
    data = records[1:]

    ragged: list[dict[str, Any]] = []
    for line, fields in data:
        if len(fields) != width:
            ragged.append({"line": line, "expected": width, "actual": len(fields)})

    # Per-column cell records: (line, value, type-or-None), in row order.
    cells: list[list[tuple[int, str, str | None]]] = [[] for _ in range(width)]
    for line, fields in data:
        for i in range(width):
            raw = fields[i] if i < len(fields) else ""
            cells[i].append((line, raw.strip(), infer_cell_type(raw)))

    row_count = len(data)
    columns: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    high_null: list[str] = []
    for i, name in enumerate(names):
        col = _profile_column(cells[i], row_count, high_null_threshold)
        col = {"index": i + 1, "name": name, **col}
        columns.append(col)
        if col["high_null"]:
            high_null.append(name)
        for line, value, ctype in cells[i]:
            if ctype is not None and ctype != col["type"] and not _is_int_in_float(ctype, col["type"]):
                drift.append(
                    {
                        "line": line,
                        "column": name,
                        "column_index": i + 1,
                        "value": value,
                        "actual_type": ctype,
                        "expected_type": col["type"],
                    }
                )
    drift.sort(key=lambda d: (d["line"], d["column_index"]))

    positions: dict[str, list[int]] = {}
    for i, name in enumerate(names):
        positions.setdefault(name, []).append(i + 1)
    duplicates = [
        {"name": name, "indices": idx}
        for name, idx in sorted(positions.items(), key=lambda kv: kv[1][0])
        if len(idx) > 1
    ]

    return {
        "dialect": dialect,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "ragged_rows": ragged,
        "duplicate_headers": duplicates,
        "high_null_columns": high_null,
        "type_drift": drift,
    }


def _is_int_in_float(ctype: str, dominant: str) -> bool:
    return ctype == "int" and dominant == "float"


def _first_line(text: str) -> str:
    if text.startswith("\ufeff"):
        text = text[1:]
    return text.splitlines()[0] if text else ""


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for each record, skipping blank lines (1-based)."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    out: list[tuple[int, list[str]]] = []
    prev_end = 0
    for fields in reader:
        start = prev_end + 1
        prev_end = reader.line_num
        if not fields or (len(fields) == 1 and not fields[0].strip()):
            continue
        out.append((start, fields))
    return out


def _profile_column(
    cells: list[tuple[int, str, str | None]], row_count: int, threshold: float
) -> dict[str, Any]:
    typed = [(v, t) for _, v, t in cells if t is not None]
    null_count = row_count - len(typed)
    null_rate = (null_count / row_count) if row_count else 0.0

    dominant = _dominant_type([t for _, t in typed])
    values = [v for v, _ in typed]
    distinct = len(set(values))

    lo: Any = None
    hi: Any = None
    if dominant in ("int", "float"):
        nums = [
            (int(v) if dominant == "int" else float(v))
            for v, t in typed
            if t in ("int", "float")
        ]
        if nums:
            lo, hi = min(nums), max(nums)
    elif dominant == "iso_date":
        dates = [v for v, t in typed if t == "iso_date"]
        if dates:
            lo, hi = min(dates), max(dates)
    elif dominant == "string":
        strs = [v for v, t in typed if t == "string"]
        if strs:
            lo, hi = min(strs), max(strs)

    return {
        "type": dominant if typed else "string",
        "null_count": null_count,
        "null_rate": round(null_rate, 6),
        "distinct_count": distinct,
        "min": lo,
        "max": hi,
        "high_null": bool(row_count) and null_rate > threshold,
    }


def _dominant_type(types: list[str]) -> str:
    if not types:
        return "string"
    counts: dict[str, int] = {}
    for t in types:
        counts[t] = counts.get(t, 0) + 1
    if counts.get("float"):
        # int counts as float once the column holds a float.
        counts["float"] += counts.pop("int", 0)
    first_seen: dict[str, int] = {}
    for idx, t in enumerate(types):
        key = "float" if t == "int" and "float" in counts else t
        first_seen.setdefault(key, idx)
    return max(counts, key=lambda k: (counts[k], -first_seen.get(k, 0)))


def _empty_report(dialect: dict[str, str]) -> dict[str, Any]:
    return {
        "dialect": dialect,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
