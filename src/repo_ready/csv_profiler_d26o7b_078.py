"""Profile CSV text: per-column types, null rates, bounds and data-quality anomalies.

The profiler reads CSV text with the standard :mod:`csv` module only.  The
first record is the header; every later non-blank record is a data row.

Per column, every non-null cell (a cell whose stripped text is empty is null)
is classified as one of ``bool``, ``int``, ``float``, ``iso_date`` or
``string``.  The column type is the most common class among its non-null
cells, where ``int`` counts as ``float`` once the column holds a ``float``.
Ties are broken by the class that appears first in the column.  Every other
non-null cell is *type drift* and is reported with its 1-based line number.
A column without non-null cells is typed ``string`` and has no drift.

Anomalies reported:

* ``ragged_rows``: data rows whose cell count differs from the header.  Such
  rows are excluded from the column statistics.
* ``duplicate_headers``: header names that occur more than once.
* ``high_null_columns``: columns whose null rate is strictly greater than
  ``high_null_threshold``.
* ``type_drift``: cells whose class differs from the column type.

Line numbers are 1-based physical line numbers of the start of the record, so
a quoted field spanning several lines is reported at its first line.  Column
indexes are 0-based.  Results are deterministic and JSON-serializable.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["COLUMN_TYPES", "profile_csv"]

COLUMN_TYPES = ("bool", "int", "float", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")

_BOOL_VALUES = frozenset({"true", "false"})


def _classify(value: str) -> str:
    """Return the class of a non-null, stripped cell value."""
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank CSV record."""
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar
    )
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        if row:
            records.append((start, row))
    return records


def _fold(classes: list[str]) -> list[str]:
    """Count ``int`` cells as ``float`` once the column holds a ``float``."""
    if "float" not in classes:
        return classes
    return ["float" if cls == "int" else cls for cls in classes]


def _column_type(folded: list[str]) -> str:
    """Return the most common class; ties go to the class seen first."""
    if not folded:
        return "string"
    counts = Counter(folded)
    first_seen: dict[str, int] = {}
    for position, cls in enumerate(folded):
        first_seen.setdefault(cls, position)
    return max(counts, key=lambda cls: (counts[cls], -first_seen[cls]))


def _bounds(column_type: str, values: list[str]) -> tuple[Any, Any]:
    """Return ``(min, max)`` of conforming values for a column type."""
    if not values or column_type == "bool":
        return None, None
    if column_type == "int":
        numbers = [int(v) for v in values]
        return min(numbers), max(numbers)
    if column_type == "float":
        numbers = [float(v) for v in values]
        return min(numbers), max(numbers)
    # iso_date strings order chronologically; strings order lexicographically.
    return min(values), max(values)


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    quotechar: str = '"',
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report holds ``dialect``, ``row_count`` (non-blank data records),
    ``columns`` (in header order), and ``anomalies``.  Empty input yields no
    columns and no rows.
    """
    records = _records(text, delimiter, quotechar)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "row_count": max(len(records) - 1, 0),
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not records:
        return report

    header_line, header_cells = records[0]
    names = [cell.strip() for cell in header_cells]
    data = records[1:]

    well_formed: list[tuple[int, list[str]]] = []
    for line, cells in data:
        if len(cells) == len(names):
            well_formed.append((line, cells))
        else:
            report["anomalies"]["ragged_rows"].append(
                {"line": line, "expected": len(names), "actual": len(cells)}
            )

    occurrences: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        occurrences.setdefault(name, []).append(index)
    for name, indexes in occurrences.items():
        if len(indexes) > 1:
            report["anomalies"]["duplicate_headers"].append(
                {"name": name, "line": header_line, "indexes": indexes}
            )

    row_total = len(well_formed)
    for index, name in enumerate(names):
        cells = [(line, row[index].strip()) for line, row in well_formed]
        non_null = [(line, value) for line, value in cells if value != ""]
        classes = [_classify(value) for _, value in non_null]
        folded = _fold(classes)
        column_type = _column_type(folded)

        conforming: list[str] = []
        for (line, value), cls, fcls in zip(non_null, classes, folded):
            if fcls == column_type:
                conforming.append(value)
            else:
                report["anomalies"]["type_drift"].append(
                    {
                        "line": line,
                        "column": name,
                        "index": index,
                        "value": value,
                        "expected": column_type,
                        "actual": cls,
                    }
                )

        null_count = row_total - len(non_null)
        null_rate = null_count / row_total if row_total else 0.0
        minimum, maximum = _bounds(column_type, conforming)
        column = {
            "index": index,
            "name": name,
            "type": column_type,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len({value for _, value in non_null}),
            "min": minimum,
            "max": maximum,
        }
        report["columns"].append(column)
        if null_rate > high_null_threshold:
            report["anomalies"]["high_null_columns"].append(
                {"name": name, "index": index, "null_rate": null_rate}
            )

    return report
