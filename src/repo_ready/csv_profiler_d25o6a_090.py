"""Profile CSV text: dialect, per-column types, nulls, bounds and anomalies.

Pure standard library (:mod:`csv` only).  :func:`profile_csv` takes CSV text
and returns a plain ``dict`` that :mod:`json` can serialise.  The same input
always gives the same report.

Dialect
-------
``delimiter`` is used when given (one character).  Otherwise the first
non-blank line decides: each of ``,`` ``;`` tab and ``|`` is tried and the one
that yields the most fields wins, ties going to the earlier candidate; a
line with a single field falls back to ``,``.  The quote character is ``"``.

Records and line numbers
------------------------
Line numbers are 1-based physical lines of the source text, so a quoted field
with embedded newlines still reports where its record starts.  Completely
blank lines are skipped.  The first remaining record is the header; every
later record is a data row.

Cell values are stripped of surrounding whitespace.  An empty cell is null.
A short (ragged) row counts its missing trailing cells as null; cells beyond
the header width are ignored for profiling but the row is still reported.

Types
-----
Each non-null cell is classified as one of:

``bool``      ``true`` or ``false``, any case.
``int``       an optional sign followed by digits.
``float``     a finite decimal or exponent number such as ``1.5``, ``.5``
              or ``1e3``.
``iso_date``  ``YYYY-MM-DD`` that is a real calendar date.
``string``    anything else.

The column type is the most common type among its non-null cells.  Once a
column holds a float, its ints count as floats.  A tie goes to the type seen
first in the column.  Every other non-null cell is type drift and is reported
with its line number.  A column with no non-null cells is typed ``string``.

Column report
-------------
Each column in header order has ``index`` (0-based), ``name``, ``type``,
``non_null_count``, ``null_count``, ``null_rate`` (of all data rows),
``distinct_count`` (distinct non-null stripped values), ``min`` and ``max``
(over the cells of the column type: numbers for int and float, ISO text for
dates, text for strings, ``None`` for bool or no values) and ``drift_count``.

Anomalies
---------
``ragged_rows``
    data rows whose width differs from the header: ``line``, ``expected``,
    ``actual``.
``duplicate_headers``
    header names used more than once: ``name`` and ``indices``.
``high_null_columns``
    columns with at least one null whose null rate is at least
    ``high_null_threshold`` (default 0.5): ``column``, ``index``,
    ``null_rate``.
``type_drift``
    cells that differ from their column type: ``line``, ``column``,
    ``index``, ``value``, ``expected``, ``found``.

Each list is sorted deterministically.
"""

from __future__ import annotations

import csv
import datetime
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "profile_csv"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_DELIMITER_CANDIDATES = (",", ";", "\t", "|")
_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")


def _classify(value: str) -> str:
    """Return the type of one stripped, non-empty cell."""
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        if math.isfinite(float(value)):
            return "float"
        return "string"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.match(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _records(text: str, delimiter: str):
    """Yield ``(start_line, fields)`` for each non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    previous = 0
    for record in reader:
        start = previous + 1
        previous = reader.line_num
        if record:
            yield start, record


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    best, best_width = ",", 1
    for candidate in _DELIMITER_CANDIDATES:
        width = len(next(csv.reader([first_line], delimiter=candidate)))
        if width > best_width:
            best, best_width = candidate, width
    return best


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    row_count: int,
    threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    """Profile one column; return ``(column, drift_items, high_null_or_None)``."""
    values = [(line, value) for line, value in cells if value != ""]
    null_count = len(cells) - len(values)
    kinds = [(line, value, _classify(value)) for line, value in values]

    effective = [kind for _, _, kind in kinds]
    if "float" in effective:
        effective = ["float" if kind == "int" else kind for kind in effective]
    counts = Counter(effective)
    first_seen: dict[str, int] = {}
    for position, kind in enumerate(effective):
        first_seen.setdefault(kind, position)
    if counts:
        column_type = max(counts, key=lambda k: (counts[k], -first_seen[k]))
    else:
        column_type = "string"

    drift: list[dict[str, Any]] = []
    conforming: list[tuple[str, str]] = []  # (raw value, effective kind)
    for (line, value, kind), eff in zip(kinds, effective):
        if eff == column_type:
            conforming.append((value, eff))
        else:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "index": index,
                    "value": value,
                    "expected": column_type,
                    "found": kind,
                }
            )

    low: Any = None
    high: Any = None
    if column_type in ("int", "float") and conforming:
        convert = int if column_type == "int" else float
        numbers = [convert(value) for value, _ in conforming]
        low, high = min(numbers), max(numbers)
    elif column_type in ("iso_date", "string") and conforming:
        texts = [value for value, _ in conforming]
        low, high = min(texts), max(texts)

    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    column = {
        "index": index,
        "name": name,
        "type": column_type,
        "non_null_count": len(values),
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in values}),
        "min": low,
        "max": high,
        "drift_count": len(drift),
    }
    high_null = None
    if null_count > 0 and null_rate >= threshold:
        high_null = {"column": name, "index": index, "null_rate": null_rate}
    return column, drift, high_null


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-ready report.

    ``delimiter`` is one character, or ``None`` to detect it.  Empty text, or
    text with no non-blank record, gives an empty report with no columns.
    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for a bad delimiter or threshold outside ``[0, 1]``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if isinstance(high_null_threshold, bool) or not isinstance(
        high_null_threshold, (int, float)
    ):
        raise TypeError("high_null_threshold must be a number")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    elif not (isinstance(delimiter, str) and len(delimiter) == 1):
        raise ValueError("delimiter must be a single character")

    records = _records(text, delimiter)
    header_line: int | None = None
    header: list[str] = []
    first = next(records, None)
    if first is not None:
        header_line, header = first[0], [cell.strip() for cell in first[1]]
    rows = list(records)
    width = len(header)

    ragged = [
        {"line": line, "expected": width, "actual": len(fields)}
        for line, fields in rows
        if len(fields) != width
    ]

    columns: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = []
        for line, fields in rows:
            raw = fields[index].strip() if index < len(fields) else ""
            cells.append((line, raw))
        column, column_drift, column_high_null = _profile_column(
            index, name, cells, len(rows), high_null_threshold
        )
        columns.append(column)
        drift.extend(column_drift)
        if column_high_null is not None:
            high_null.append(column_high_null)

    name_indices: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        name_indices.setdefault(name, []).append(index)
    duplicates = [
        {"name": name, "indices": indices}
        for name, indices in name_indices.items()
        if len(indices) > 1
    ]

    drift.sort(key=lambda item: (item["line"], item["index"]))
    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": header_line,
        "row_count": len(rows),
        "column_count": width,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
