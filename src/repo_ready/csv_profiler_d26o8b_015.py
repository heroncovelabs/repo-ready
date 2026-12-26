"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`).  :func:`profile_csv` takes CSV text and
returns a JSON-serializable report dict:

- ``dialect``: detected ``delimiter`` and ``quotechar`` (from a fixed candidate set);
- ``columns``: one entry per header column, in header order, each with
  ``name``, ``index``, ``type`` (``int``, ``float``, ``bool``, ``iso_date``,
  ``string`` or ``empty``), ``count``, ``null_count``, ``null_rate``,
  ``distinct_count``, ``min`` and ``max`` (``None`` when not applicable);
- ``anomalies``: list of dicts with ``kind``, ``line`` (1-based physical line
  number of the record in the text), ``column`` and ``detail``.

Anomaly kinds:

- ``ragged_row``: a data row whose field count differs from the header;
- ``duplicate_header``: a header name that already appeared earlier;
- ``high_null_column``: a column whose null rate is at least ``null_threshold``;
- ``type_drift``: a value whose type differs from the column's inferred type.

Column types are inferred from non-null values: the narrowest type that fits
all of them, in the order bool < int < float < iso_date < string.  Columns
with only null values are typed ``empty``.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Sequence
from datetime import date
from typing import Any

__all__ = ["DEFAULT_NULL_THRESHOLD", "profile_csv"]

DEFAULT_NULL_THRESHOLD = 0.5

_DELIMITER_CANDIDATES = (",", ";", "\t", "|")
_NULL_VALUES = frozenset({"", "na", "n/a", "null", "none", "nan"})
_BOOL_VALUES = frozenset({"true", "false", "yes", "no", "t", "f", "y", "n"})
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")

_TYPE_ORDER = ("bool", "int", "float", "iso_date", "string")


def _check_threshold(null_threshold: float) -> None:
    if isinstance(null_threshold, bool) or not isinstance(null_threshold, (int, float)):
        raise ValueError("null_threshold must be a number between 0 and 1")
    if not 0 <= null_threshold <= 1:
        raise ValueError("null_threshold must be between 0 and 1")


def _sniff_dialect(text: str) -> tuple[str, str]:
    """Pick the candidate delimiter giving the most consistent field count.

    Ties are broken by candidate order, so the result is deterministic.
    """
    first_lines = [line for line in text.splitlines() if line.strip()][:20]
    best = ","
    best_score = (-1, -1)
    for delimiter in _DELIMITER_CANDIDATES:
        counts = [len(next(csv.reader([line], delimiter=delimiter))) for line in first_lines]
        if not counts:
            break
        width = counts[0]
        if width < 2:
            continue
        consistent = sum(1 for c in counts if c == width)
        score = (consistent, width)
        if score > best_score:
            best_score = score
            best = delimiter
    return best, '"'


def _classify(value: str) -> str:
    """Return the narrowest type name for a non-null, stripped value."""
    lowered = value.lower()
    if lowered in _BOOL_VALUES:
        return "bool"
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        return "float"
    if _ISO_DATE_RE.match(value):
        try:
            date.fromisoformat(value)
            return "iso_date"
        except ValueError:
            return "string"
    return "string"


def _column_type(types: set[str]) -> str:
    """Combine per-value types into one column type."""
    if not types:
        return "empty"
    if types == {"bool"}:
        return "bool"
    if types <= {"int"}:
        return "int"
    if types <= {"int", "float"}:
        return "float"
    if types == {"iso_date"}:
        return "iso_date"
    return "string"


def _min_max(values: list[str], col_type: str) -> tuple[Any, Any]:
    """Return min and max of non-null values, typed by the column type."""
    if not values:
        return None, None
    if col_type in ("int", "float"):
        nums = [float(v) if col_type == "float" else int(v) for v in values]
        return min(nums), max(nums)
    if col_type == "bool":
        return None, None
    if col_type == "iso_date":
        dates = [date.fromisoformat(v) for v in values]
        return min(dates).isoformat(), max(dates).isoformat()
    return min(values), max(values)




def _dominant_type(types: list[str]) -> str | None:
    """Most common per-value type; ties go to the earliest in ``_TYPE_ORDER``."""
    if not types:
        return None
    return max(_TYPE_ORDER, key=lambda t: (types.count(t), -_TYPE_ORDER.index(t)))


def _compatible(value_type: str, dominant: str) -> bool:
    if value_type == dominant:
        return True
    return dominant == "float" and value_type == "int"


def profile_csv(
    text: str,
    *,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first record is the header.  Rows are data rows; a row whose field
    count differs from the header is ``ragged_row`` and its missing fields
    count as nulls.  Extra fields of a ragged row are ignored for statistics.
    Values are stripped of surrounding whitespace before use.

    ``type_drift`` is reported for a value whose type is incompatible with the
    column's dominant (most common) value type, when that dominant type is not
    ``string``.  Raises :class:`ValueError` for a non-string ``text`` or an
    invalid ``null_threshold``.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    _check_threshold(null_threshold)

    delimiter, quotechar = _sniff_dialect(text)
    dialect = {"delimiter": delimiter, "quotechar": quotechar}
    report_anomalies: list[dict[str, Any]] = []

    reader = csv.reader(io.StringIO(text), delimiter=delimiter, quotechar=quotechar)
    header: list[str] | None = None
    header_line = 0
    rows: list[tuple[int, list[str]]] = []  # (1-based start line, fields)
    prev_line = 0
    for record in reader:
        start = prev_line + 1
        prev_line = reader.line_num
        if not record:
            continue  # blank line: counted for line numbers, not a record
        if header is None:
            header = [field.strip() for field in record]
            header_line = start
            continue
        rows.append((start, [field.strip() for field in record]))

    if header is None:
        return {"dialect": dialect, "row_count": 0, "columns": [], "anomalies": []}

    seen: set[str] = set()
    for index, name in enumerate(header):
        if name in seen:
            report_anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "detail": f"header name {name!r} at column {index + 1} is duplicated",
                }
            )
        seen.add(name)

    width = len(header)
    for start, fields in rows:
        if len(fields) != width:
            report_anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": start,
                    "column": None,
                    "detail": f"expected {width} fields, got {len(fields)}",
                }
            )

    row_count = len(rows)
    columns: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        values: list[str] = []
        types: list[str] = []
        null_count = 0
        for _start, fields in rows:
            value = fields[index] if index < len(fields) else ""
            if value.lower() in _NULL_VALUES:
                null_count += 1
                continue
            values.append(value)
            types.append(_classify(value))
        col_type = _column_type(set(types))
        low, high = _min_max(values, col_type)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        columns.append(
            {
                "name": name,
                "index": index,
                "type": col_type,
                "count": row_count,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len(set(values)),
                "min": low,
                "max": high,
            }
        )
        if row_count and null_rate >= null_threshold:
            report_anomalies.append(
                {
                    "kind": "high_null_column",
                    "line": None,
                    "column": name,
                    "detail": f"null rate {null_rate} >= threshold {null_threshold}",
                }
            )
        dominant = _dominant_type(types)
        if dominant is None or dominant == "string":
            continue
        for start, fields in rows:
            value = fields[index] if index < len(fields) else ""
            if value.lower() in _NULL_VALUES:
                continue
            value_type = _classify(value)
            if not _compatible(value_type, dominant):
                report_anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": start,
                        "column": name,
                        "detail": f"value {value!r} is {value_type}, column is {dominant}",
                    }
                )

    report_anomalies.sort(key=lambda a: (a["line"] or 0, a["kind"], a["column"] or ""))
    return {
        "dialect": dialect,
        "row_count": row_count,
        "columns": columns,
        "anomalies": report_anomalies,
    }
