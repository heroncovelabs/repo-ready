"""Profile CSV text: column types, null rates, bounds and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module only and
returns a JSON-serializable report.  Columns are reported in header order.

Cell classification (after stripping surrounding whitespace):

* a cell that is empty after stripping is *null* and takes part in no type vote;
* ``int``: optional sign followed by ASCII digits;
* ``float``: a decimal number (an ``int`` is also a valid ``float``);
* ``bool``: ``true`` or ``false`` (case-insensitive);
* ``iso_date``: a valid ``YYYY-MM-DD`` calendar date;
* ``string``: anything else.

Column type: the most common class among non-null cells decides.  Once a column
holds a float, its int cells count as float.  Ties go to the more general type
(``string`` is the most general).  A column without non-null cells is ``string``.
Every non-null cell whose class differs from the decided type is *type drift*,
reported with its 1-based line number; in a float column int cells are not drift.

Anomalies:

* ``ragged_rows``: data rows whose field count differs from the header's.  Missing
  trailing cells count as null for profiling; surplus cells are not profiled.
* ``duplicate_headers``: header names (after stripping) that occur more than once.
* ``high_null_columns``: columns whose null rate is above ``high_null_threshold``.
* ``type_drift``: cells that disagree with their column's decided type.

Line numbers are 1-based physical line numbers of the record's first line.
Blank lines are skipped and are not data rows.  Distinct counts and bounds use
the non-null cells; bounds cover only cells of the decided type (``min``/``max``
are ``None`` for bool columns).  Only the Python standard library is used.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["profile_csv"]

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")

# Higher value = more general type; used to break ties between type counts.
_GENERALITY = {"int": 0, "float": 1, "bool": 2, "iso_date": 2, "string": 3}


def _classify(value: str) -> str:
    """Return the type class of a stripped, non-empty cell value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _decide_type(classes: list[str]) -> str:
    """Pick the column type from the classes of its non-null cells."""
    if not classes:
        return "string"
    counts = Counter(classes)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    return max(counts, key=lambda t: (counts[t], _GENERALITY[t]))


def _bounds(column_type: str, values: list[str]) -> tuple[object, object]:
    """Return ``(min, max)`` of conforming values for a column of ``column_type``."""
    if column_type == "bool" or not values:
        return None, None
    if column_type == "int":
        converted: list = [int(v) for v in values]
    elif column_type == "float":
        converted = [float(v) for v in values]
    else:  # iso_date and string compare correctly as ISO / lexical strings
        converted = list(values)
    return min(converted), max(converted)


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header.  Empty or blank-only input yields
    ``row_count`` 0 and no columns.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    records: list[tuple[int, list[str]]] = []
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        if fields:  # csv yields [] for blank lines
            records.append((start, fields))

    header_line: int | None = None
    header: list[str] = []
    data: list[tuple[int, list[str]]] = []
    if records:
        header_line, header_fields = records[0]
        header = [name.strip() for name in header_fields]
        data = records[1:]

    width = len(header)
    anomalies: dict[str, list] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }

    for line, fields in data:
        if len(fields) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(fields)}
            )

    name_positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        name_positions.setdefault(name, []).append(index)
    for name, positions in name_positions.items():
        if len(positions) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "line": header_line, "indices": positions}
            )

    row_count = len(data)
    columns: list[dict] = []
    drift: list[dict] = []
    for index, name in enumerate(header):
        cells = [
            (line, (fields[index] if index < len(fields) else "").strip())
            for line, fields in data
        ]
        non_null = [(line, value) for line, value in cells if value]
        classes = [(line, value, _classify(value)) for line, value in non_null]
        column_type = _decide_type([cls for _, _, cls in classes])

        conforming: list[str] = []
        for line, value, cls in classes:
            if cls == column_type or (column_type == "float" and cls == "int"):
                conforming.append(value)
            else:
                drift.append(
                    {
                        "line": line,
                        "column": name,
                        "index": index,
                        "value": value,
                        "expected_type": column_type,
                        "actual_type": cls,
                    }
                )

        null_count = row_count - len(non_null)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        low, high = _bounds(column_type, conforming)
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in non_null}),
                "min": low,
                "max": high,
            }
        )
        if row_count and null_rate > high_null_threshold:
            anomalies["high_null_columns"].append(
                {"index": index, "name": name, "null_rate": null_rate}
            )

    drift.sort(key=lambda d: (d["line"], d["index"]))
    anomalies["type_drift"] = drift

    return {
        "dialect": {"delimiter": delimiter},
        "header_line": header_line,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }
