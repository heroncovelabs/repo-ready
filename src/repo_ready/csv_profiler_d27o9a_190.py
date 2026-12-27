"""Profile CSV text: dialect, per-column statistics and data-quality issues.

Only the Python standard library (``csv``, ``re``, ``datetime``) is used.

Dialect
    The delimiter is taken from ``delimiter`` when given; otherwise the
    candidate in ``DELIMITER_CANDIDATES`` that yields the widest first record
    wins (ties keep candidate order, default ``","``).

Cell types
    ``int``, ``float``, ``bool`` (``true``/``false``, any case), ``iso_date``
    (a valid ``YYYY-MM-DD`` date) or ``string``.  Blank cells are nulls.

Column type
    * all non-null cells are ints or floats -> ``float`` if any float else ``int``;
    * otherwise the most frequent cell type (ties resolved by ``TYPE_ORDER``);
    * a column without non-null cells is ``string``.

Issues (each carries a 1-based ``line`` where applicable)
    * ``duplicate_header``: a header name occurs more than once (line of header).
    * ``ragged_row``: a record has a different number of fields than the header.
    * ``type_drift``: a non-null cell whose type does not fit a typed column
      (string columns accept any value).
    * ``high_null``: a column's null rate is strictly above the threshold.

Missing cells in short (ragged) rows count as nulls; extra cells beyond the
header are ignored.  Blank lines are skipped.  Output is deterministic and
JSON-serializable.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import re
from collections import Counter
from typing import Any

__all__ = [
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "DELIMITER_CANDIDATES",
    "TYPE_ORDER",
    "infer_cell_type",
    "profile_csv",
]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def infer_cell_type(value: str) -> str | None:
    """Return the type of one cell, or ``None`` for a blank (null) cell."""
    text = value.strip()
    if not text:
        return None
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if text.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(text):
        try:
            _dt.date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(first_line, fields)`` for every CSV record in ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    out: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            return out
        out.append((start, row))


def _detect_delimiter(text: str) -> str:
    best, best_width = ",", 1
    for candidate in DELIMITER_CANDIDATES:
        try:
            for row in csv.reader(io.StringIO(text, newline=""), delimiter=candidate):
                if row:
                    if len(row) > best_width:
                        best, best_width = candidate, len(row)
                    break
        except csv.Error:
            continue
    return best


def _column_type(counts: Counter) -> str:
    if not counts:
        return "string"
    if set(counts) <= {"int", "float"}:
        return "float" if "float" in counts else "int"
    return sorted(counts, key=lambda t: (-counts[t], TYPE_ORDER.index(t)))[0]


def _fits(cell_type: str, column_type: str) -> bool:
    if column_type == "string":
        return True
    return cell_type == column_type or (column_type == "float" and cell_type == "int")


def _bounds(column_type: str, values: list[str]) -> tuple[Any, Any]:
    if column_type == "bool" or not values:
        return None, None
    if column_type == "int":
        nums = [int(v) for v in values]
        return min(nums), max(nums)
    if column_type == "float":
        nums = [float(v) for v in values]
        return min(nums), max(nums)
    return min(values), max(values)


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    Raises ``TypeError`` if ``text`` is not a ``str``, ``ValueError`` if
    ``delimiter`` is not a single character, ``high_null_threshold`` is not a
    number in ``[0, 1]`` or the text is malformed CSV.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if (
        isinstance(high_null_threshold, bool)
        or not isinstance(high_null_threshold, (int, float))
        or not 0 <= high_null_threshold <= 1
    ):
        raise ValueError("high_null_threshold must be a number between 0 and 1")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    elif not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    if text.startswith("\ufeff"):
        text = text[1:]
    try:
        records = [(line, row) for line, row in _records(text, delimiter) if row]
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from exc

    dialect = {"delimiter": delimiter, "quotechar": '"'}
    if not records:
        return {"dialect": dialect, "header": [], "row_count": 0, "columns": [], "issues": []}

    header_line, header = records[0]
    data = records[1:]
    width = len(header)
    row_count = len(data)
    issues: list[dict[str, Any]] = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, 1):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            issues.append(
                {"kind": "duplicate_header", "line": header_line, "column": name, "columns": indexes}
            )

    for line, row in data:
        if len(row) != width:
            issues.append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(row)}
            )

    columns: list[dict[str, Any]] = []
    for position, name in enumerate(header):
        nulls = 0
        cells: list[tuple[int, str, str]] = []
        for line, row in data:
            raw = row[position].strip() if position < len(row) else ""
            cell_type = infer_cell_type(raw)
            if cell_type is None:
                nulls += 1
            else:
                cells.append((line, raw, cell_type))

        column_type = _column_type(Counter(kind for _, _, kind in cells))
        for line, raw, cell_type in cells:
            if not _fits(cell_type, column_type):
                issues.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "value": raw,
                        "expected_type": column_type,
                        "actual_type": cell_type,
                    }
                )

        null_ratio = nulls / row_count if row_count else 0.0
        if row_count and null_ratio > high_null_threshold:
            issues.append({"kind": "high_null", "column": name, "null_rate": round(null_ratio, 6)})

        values = [raw for _, raw, _ in cells]
        fitting = [raw for _, raw, kind in cells if _fits(kind, column_type)]
        low, high = _bounds(column_type, fitting)
        columns.append(
            {
                "index": position + 1,
                "name": name,
                "type": column_type,
                "null_count": nulls,
                "null_rate": round(null_ratio, 6),
                "distinct_count": len(set(values)),
                "min": low,
                "max": high,
            }
        )

    issues.sort(key=lambda i: (i.get("line", 0), i["kind"], str(i.get("column", ""))))
    return {
        "dialect": dialect,
        "header": list(header),
        "row_count": row_count,
        "columns": columns,
        "issues": issues,
    }
