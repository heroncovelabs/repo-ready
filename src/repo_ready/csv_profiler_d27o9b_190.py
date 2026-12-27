"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`re`, :mod:`datetime`).  The entry
point :func:`profile_csv` takes CSV *text* and returns a JSON-serializable
report::

    report = profile_csv("id,amount\\n1,2.5\\n2,x\\n")

Report layout
-------------
``dialect``
    ``{"delimiter": str, "quotechar": '"'}``.  Unless ``delimiter`` is given,
    the candidates ``,`` ``;`` tab and ``|`` are scored on the whole text: the
    most rows agreeing with the header width wins, then the wider header,
    then candidate order.  If no candidate splits the header, ``,`` is used.
``row_count``
    Number of data records (header excluded, blank lines skipped).
``column_count``
    Number of header fields.
``columns``
    One entry per header field, in column order: ``index`` (1-based),
    ``name``, ``type``, ``non_null_count``, ``null_count``, ``null_rate``,
    ``distinct_count``, ``min``, ``max``.  A missing cell in a short row
    counts as null.

``anomalies``
    ``ragged_rows``      ``{"line", "expected", "actual"}``
    ``duplicate_headers`` ``{"name", "columns"}`` (1-based column indexes)
    ``high_null_columns`` ``{"index", "name", "null_rate"}``
    ``type_drift``       ``{"line", "column", "value", "expected_type"}``

Type rules
----------
Each non-null cell (whitespace-stripped; empty means null) is classified as
``bool`` (true/false, any case), ``int``, ``float`` (finite numbers only),
``iso_date`` (``YYYY-MM-DD`` that is a real date) or ``string``.  The column
type is the most common class, ties going to the class seen first.  Once the
column holds a float, ints count as floats.  Every other non-null cell is
type drift and is reported with its physical 1-based line number.  A column
with no non-null cells is typed ``string``.  ``min``/``max`` cover the
conforming cells only: numbers for int/float, ISO text for dates, text for
strings and ``None`` for bool.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv", "DEFAULT_DELIMITERS"]

DEFAULT_DELIMITERS: tuple[str, ...] = (",", ";", "\t", "|")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_WORDS = {"true": True, "false": False}


def _classify(value: str) -> str:
    """Return the class name of one stripped, non-empty cell."""
    if value.lower() in _BOOL_WORDS:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        if math.isfinite(float(value)):
            return "float"
        return "string"
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _records(text: str, delimiter: str):
    """Yield ``(start_line, fields)`` for each CSV record in ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            raise ValueError(f"line {start}: {exc}") from exc
        yield start, fields


def _detect_delimiter(text: str) -> str:
    best_key: tuple[int, int] | None = None
    best = ","  # a single-field header says nothing about the delimiter
    for candidate in DEFAULT_DELIMITERS:
        rows = [fields for _, fields in _records(text, candidate) if fields]
        if not rows:
            break
        width = len(rows[0])
        if width < 2:
            continue
        consistent = sum(1 for row in rows if len(row) == width)
        key = (consistent, width)
        if best_key is None or key > best_key:
            best_key = key
            best = candidate
    return best


def _column_report(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    row_count: int,
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Profile one column.  ``cells`` holds ``(line, value)`` for present cells.

    Returns the column report, its type-drift entries and the high-null flag.
    """
    non_null = [(line, value) for line, value in cells if value != ""]
    classes = [(line, value, _classify(value)) for line, value in non_null]

    # Ordered by first appearance so ties resolve deterministically.
    counts: Counter[str] = Counter()
    for _, _, cls in classes:
        counts[cls] += 1
    if "float" in counts:
        # Ints count as floats once the column holds a float.
        merged: Counter[str] = Counter()
        for cls, n in counts.items():
            merged["float" if cls == "int" else cls] += n
        counts = merged
    classes = [
        (line, value, "float" if cls == "int" and "float" in counts else cls)
        for line, value, cls in classes
    ]
    first_seen: dict[str, int] = {}
    for _, _, cls in classes:
        first_seen.setdefault(cls, len(first_seen))
    if counts:
        winner = max(counts, key=lambda c: (counts[c], -first_seen[c]))
    else:
        winner = "string"

    drift: list[dict[str, Any]] = []
    conforming: list[str] = []
    for line, value, cls in classes:
        if cls == winner:
            conforming.append(value)
        else:
            drift.append(
                {"line": line, "column": index, "value": value, "expected_type": winner}
            )

    minimum: Any = None
    maximum: Any = None
    if conforming:
        if winner == "int":
            numbers = [int(v) for v in conforming]
            minimum, maximum = min(numbers), max(numbers)
        elif winner == "float":
            numbers = [float(v) for v in conforming]
            minimum, maximum = min(numbers), max(numbers)
        elif winner == "iso_date":
            minimum, maximum = min(conforming), max(conforming)
        elif winner == "string":
            minimum, maximum = min(conforming), max(conforming)

    null_count = row_count - len(non_null)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    report = {
        "index": index,
        "name": name,
        "type": winner,
        "non_null_count": len(non_null),
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in non_null}),
        "min": minimum,
        "max": maximum,
    }
    high_null = bool(row_count) and null_rate >= high_null_threshold
    return report, drift, high_null


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and report schema, data-quality anomalies.

    ``delimiter`` overrides dialect detection.  A column is high-null when its
    null rate is at least ``high_null_threshold``.  Empty text yields an empty
    report.  Raises :class:`ValueError` on malformed CSV (for example a
    stray quote) with the physical line number.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    elif len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    header: list[str] | None = None
    data: list[tuple[int, list[str]]] = []
    for start, fields in _records(text, delimiter):
        if not fields:
            continue  # blank line
        if header is None:
            header = [field.strip() for field in fields]
            continue
        data.append((start, fields))

    anomalies: dict[str, list[dict[str, Any]]] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    dialect = {"delimiter": delimiter, "quotechar": '"'}
    if header is None:
        return {
            "dialect": dialect,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": anomalies,
        }

    width = len(header)
    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    for name, where in positions.items():
        if len(where) > 1:
            anomalies["duplicate_headers"].append({"name": name, "columns": where})

    for line, fields in data:
        if len(fields) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(fields)}
            )

    row_count = len(data)
    columns: list[dict[str, Any]] = []
    for index in range(width):
        cells = [
            (line, fields[index].strip())
            for line, fields in data
            if index < len(fields)
        ]
        # A short row's missing cell is null, so pad to the row count.
        present = len(cells)
        cells.extend((0, "") for _ in range(row_count - present))
        column, drift, high_null = _column_report(
            index + 1, header[index], cells, row_count, high_null_threshold
        )
        if high_null:
            anomalies["high_null_columns"].append(
                {"index": column["index"], "name": column["name"], "null_rate": column["null_rate"]}
            )
        anomalies["type_drift"].extend(drift)
        columns.append(column)

    anomalies["type_drift"].sort(key=lambda d: (d["line"], d["column"]))
    return {
        "dialect": dialect,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }
