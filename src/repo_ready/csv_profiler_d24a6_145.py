"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Entry point: :func:`profile_csv`.  It takes CSV text and returns a plain,
JSON-serializable ``dict``:

``dialect``
    ``{"delimiter": str, "quotechar": str}``.  Unless ``delimiter`` is given,
    the delimiter is chosen from ``, ; TAB |`` as the candidate under which the
    most rows share the same field count (more than one field); ties go to the
    earlier candidate, and ``,`` is used when no candidate yields more than one
    field.

``row_count`` / ``column_count``
    Data rows (blank lines and the header excluded) and header width.

``columns``
    One entry per header column, in header order::

        {"name", "index", "type", "null_count", "null_rate", "distinct_count",
         "min", "max"}

    ``type`` is one of ``int``, ``float``, ``bool``, ``iso_date`` or ``string``.
    A cell is null when it is empty or whitespace-only.  Cells are classified
    individually; the column type is the most general fit of its non-null
    cells (``int`` and ``float`` mix to ``float``; anything else mixed is
    ``string``).  An all-null column is ``string``.  ``min``/``max`` are numeric
    for numeric columns, ISO-string order for dates, lexicographic for strings
    and ``None`` for bools or when there are no non-null cells.  Rates are
    ``None`` when there are no data rows.

``anomalies``
    * ``ragged_rows``: ``{"line", "expected", "actual"}`` for rows whose field
      count differs from the header.  Missing cells count as null; extra cells
      are ignored for profiling.
    * ``duplicate_headers``: ``{"name", "columns", "line"}`` for header names
      (after stripping whitespace) that occur more than once; ``columns`` are
      0-based indices and ``line`` is the header's 1-based line number.
    * ``high_null_columns``: ``{"name", "null_rate", "threshold"}`` for columns
      whose null rate is at least ``high_null_threshold``.
    * ``type_drift_rows``: ``{"line", "column", "value", "expected_type",
      "actual_type"}`` for non-null cells whose type differs from the column's
      dominant cell type (``int`` cells are compatible with a ``float``
      dominant type).

Line numbers are 1-based physical line numbers of the record's first line,
so a quoted field spanning several lines is reported at the line it starts on.
Output ordering is fully determined by the input: columns in header order,
anomalies in line order.  Only the standard library is used.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv", "CANDIDATE_DELIMITERS"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_TYPE_PRIORITY = ("int", "float", "bool", "iso_date", "string")
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _classify(value: str) -> str | None:
    """Return the cell type of a stripped, non-empty value (None for null)."""
    if value == "":
        return None
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.match(value):
        try:
            _dt.date.fromisoformat(value)
            return "iso_date"
        except ValueError:
            pass
    return "string"


def _parse_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        if not fields or (len(fields) == 1 and fields[0].strip() == ""):
            continue
        records.append((start, fields))
    return records


def _detect_delimiter(text: str) -> str:
    best = ","
    best_score: tuple[int, int] | None = None
    for candidate in CANDIDATE_DELIMITERS:
        try:
            records = _parse_records(text, candidate)
        except csv.Error:
            continue
        counts = Counter(len(fields) for _, fields in records)
        if not counts:
            continue
        # Most common width; ties prefer the wider one for determinism.
        width, consistent = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
        if width <= 1:
            continue
        score = (consistent, width)
        if best_score is None or score > best_score:
            best, best_score = candidate, score
    return best


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("high_null_threshold must be a number")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    return float(threshold)


def _resolve_type(kinds: set[str]) -> str:
    if not kinds:
        return "string"
    if kinds <= {"int", "float"}:
        return "float" if "float" in kinds else "int"
    if len(kinds) == 1:
        return next(iter(kinds))
    return "string"


def _column_bounds(column_type: str, values: list[str]) -> tuple[Any, Any]:
    if not values or column_type == "bool":
        return None, None
    if column_type in ("int", "float"):
        numbers = [float(v) if column_type == "float" else int(v) for v in values]
        return min(numbers), max(numbers)
    return min(values), max(values)


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report."""
    threshold = _validate_threshold(high_null_threshold)
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    elif len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    records = _parse_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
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
    if not records:
        return report

    header_line, header_raw = records[0]
    headers = [h.strip() for h in header_raw]
    width = len(headers)
    data = records[1:]
    report["row_count"] = len(data)
    report["column_count"] = width

    anomalies = report["anomalies"]

    seen: dict[str, list[int]] = {}
    for index, name in enumerate(headers):
        seen.setdefault(name, []).append(index)
    for name, indices in seen.items():
        if len(indices) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "columns": indices, "line": header_line}
            )

    # Per-column cell data, with missing cells padded as null.
    cells: list[list[str]] = [[] for _ in range(width)]
    for line, fields in data:
        if len(fields) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(fields)}
            )
        for index in range(width):
            cells[index].append(fields[index].strip() if index < len(fields) else "")

    row_count = len(data)
    drift: list[tuple[int, int, dict[str, Any]]] = []
    for index, name in enumerate(headers):
        column_cells = cells[index]
        kinds = [_classify(v) for v in column_cells]
        present = [(v, k) for v, k in zip(column_cells, kinds) if k is not None]
        null_count = row_count - len(present)
        null_rate = round(null_count / row_count, 4) if row_count else None

        column_type = _resolve_type({k for _, k in present})
        values = [v for v, _ in present]
        minimum, maximum = _column_bounds(column_type, values)

        report["columns"].append(
            {
                "name": name,
                "index": index,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len(set(values)),
                "min": minimum,
                "max": maximum,
            }
        )

        if row_count and null_count / row_count >= threshold:
            anomalies["high_null_columns"].append(
                {"name": name, "null_rate": null_rate, "threshold": threshold}
            )

        if present:
            dominant = max(
                Counter(k for _, k in present).items(),
                key=lambda kv: (kv[1], -_TYPE_PRIORITY.index(kv[0])),
            )[0]
            for (line, _), value, kind in zip(data, column_cells, kinds):
                if kind is None or kind == dominant:
                    continue
                if dominant == "float" and kind == "int":
                    continue
                drift.append(
                    (
                        line,
                        index,
                        {
                            "line": line,
                            "column": name,
                            "value": value,
                            "expected_type": dominant,
                            "actual_type": kind,
                        },
                    )
                )

    drift.sort(key=lambda item: (item[0], item[1]))
    anomalies["type_drift_rows"] = [item[2] for item in drift]
    return report
