"""Profile CSV text: dialect, column types, null/distinct stats and anomalies.

:func:`profile_csv` reads CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report.  Columns are listed in header order.  For
each column the report gives the inferred type (``int``, ``float``, ``bool``,
``iso_date`` or ``string``), null count and rate, distinct non-null value
count and min/max bounds.

Data-quality anomalies are reported with 1-based physical line numbers:

* ``ragged_rows``: data rows whose field count differs from the header.
* ``duplicate_headers``: header names that occur more than once.
* ``high_null_columns``: columns whose null rate is at least ``null_threshold``.
* ``type_drift``: cells in a string-typed column that disagree with the
  majority type of that column (only when one non-string type holds a strict
  majority of the non-null cells).

Blank lines are skipped.  A cell is null when it is empty after stripping
whitespace; cells missing from a ragged row count as null.  Only the Python
standard library is used and results are deterministic.
"""

from __future__ import annotations

import csv
import datetime
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv"]

_DELIMITER_CANDIDATES = ",;\t|"
_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Return a profile report for CSV ``text``.

    ``delimiter`` is sniffed from the text when omitted.  ``null_threshold``
    is the null rate (0 to 1 inclusive) at or above which a column is high-null.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not 0 <= null_threshold <= 1:
        raise ValueError("null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    elif not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    records = _read_records(text, delimiter)
    if not records:
        return {
            "delimiter": delimiter,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        }

    header_line, header = records[0]
    names = [cell.strip() for cell in header]
    rows = records[1:]
    ncols = len(names)
    total = len(rows)

    ragged_rows = [
        {"line": line, "expected": ncols, "found": len(row)}
        for line, row in rows
        if len(row) != ncols
    ]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "line": header_line, "indexes": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    columns: list[dict[str, Any]] = []
    high_null_columns: list[str] = []
    type_drift: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        cells: list[tuple[int, str, str]] = []  # (line, value, kind) for non-null
        null_count = 0
        for line, row in rows:
            value = row[index].strip() if index < len(row) else ""
            if value:
                cells.append((line, value, _classify(value)))
            else:
                null_count += 1

        kinds = Counter(kind for _, _, kind in cells)
        col_type = _column_type(kinds)
        null_rate = round(null_count / total, 4) if total else 0.0
        values = [value for _, value, _ in cells]
        low, high = _bounds(col_type, values)
        columns.append(
            {
                "index": index,
                "name": name,
                "type": col_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len(set(values)),
                "min": low,
                "max": high,
            }
        )
        if null_count and null_rate >= null_threshold:
            high_null_columns.append(name)

        if col_type == "string":
            dominant = _dominant_kind(kinds, len(cells))
            if dominant is not None:
                for line, value, kind in cells:
                    if kind != dominant:
                        type_drift.append(
                            {
                                "line": line,
                                "index": index,
                                "column": name,
                                "expected": dominant,
                                "found": kind,
                                "value": value,
                            }
                        )

    type_drift.sort(key=lambda item: (item["line"], item["index"]))
    return {
        "delimiter": delimiter,
        "row_count": total,
        "column_count": ncols,
        "columns": columns,
        "ragged_rows": ragged_rows,
        "duplicate_headers": duplicate_headers,
        "high_null_columns": high_null_columns,
        "type_drift": type_drift,
    }


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=_DELIMITER_CANDIDATES).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, row)`` pairs, skipping blank lines."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    while True:
        line = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            return records
        if not row or (len(row) == 1 and not row[0].strip()):
            continue
        records.append((line, row))


def _classify(value: str) -> str:
    """Return the type of a non-empty, stripped cell value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float" if math.isfinite(float(value)) else "string"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(kinds: Counter) -> str:
    present = set(kinds)
    if not present:
        return "string"
    if len(present) == 1:
        return present.pop()
    if present == {"int", "float"}:
        return "float"
    return "string"


def _dominant_kind(kinds: Counter, total: int) -> str | None:
    """Return the non-string kind holding a strict majority of ``total`` cells."""
    best = None
    for kind in _TYPE_ORDER:
        if kind == "string":
            continue
        if kinds.get(kind, 0) and (best is None or kinds[kind] > kinds[best]):
            best = kind
    if best is not None and kinds[best] * 2 > total:
        return best
    return None


def _bounds(col_type: str, values: list[str]) -> tuple[Any, Any]:
    if not values or col_type == "bool":
        return None, None
    if col_type == "int":
        numbers: list[Any] = [int(value) for value in values]
    elif col_type == "float":
        numbers = [float(value) for value in values]
    else:
        numbers = values  # ISO dates and strings compare lexically
    return min(numbers), max(numbers)
