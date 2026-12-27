"""Deterministic CSV schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib ``csv`` module only and returns
a JSON-serializable report:

- per-column inferred type (``bool``, ``int``, ``float``, ``iso_date``,
  ``string``), null count/rate, distinct count and min/max bounds;
- ragged rows (field count differs from the header), duplicate header names,
  high-null columns and type-drift cells, each with 1-based physical line
  numbers.

Type inference per column: every non-null cell is classified on its own.  The
most common label decides the column type; ``int`` counts as ``float`` once the
column holds any ``float``.  Ties go to the more general type (``string`` before
``float``, ``float`` before ``int``, ``int`` before ``iso_date``, ``iso_date``
before ``bool``).  Every other non-null cell is type drift and is reported with
its line, regardless of how short the column is.

Null cells are empty after stripping whitespace.  Cell values are stripped
before classification.  Blank lines are skipped.  Ragged rows are reported and
excluded from column statistics.  Bounds are computed over conforming cells
only.  Output is sorted by column position, so the same input always yields the
same report.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import re
from collections import Counter
from typing import Any

COLUMN_TYPES = ("bool", "int", "float", "iso_date", "string")

DEFAULT_NULL_THRESHOLD = 0.5

# Most general first; used to break ties between equally common labels.
_GENERALITY = ("string", "float", "int", "iso_date", "bool")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _classify(value: str) -> str:
    """Return the type label of one stripped, non-empty cell."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _choose_type(labels: list[str]) -> str:
    """Pick the column type from the per-cell labels of non-null cells."""
    counts: Counter[str] = Counter(labels)
    if "float" in counts:
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return "string"
    # Highest count wins; on a tie the most general label (lowest rank) wins.
    return max(counts, key=lambda label: (counts[label], -_GENERALITY.index(label)))


def _conforms(label: str, chosen: str) -> bool:
    return label == chosen or (chosen == "float" and label == "int")


def _bounds(values: list[str], chosen: str) -> tuple[Any, Any]:
    """Min/max over conforming values of the chosen type."""
    if not values or chosen == "bool":
        return None, None
    if chosen == "int":
        numbers = [int(v) for v in values]
        return min(numbers), max(numbers)
    if chosen == "float":
        numbers_f = [float(v) for v in values]
        return min(numbers_f), max(numbers_f)
    # iso_date and string: ISO-8601 dates sort chronologically as text.
    return min(values), max(values)


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    quotechar: str = '"',
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank record is the header.

    Empty input (or input without any non-blank record) yields a report with no
    columns and no rows.  Raises ``ValueError`` for an invalid dialect or
    threshold.
    """
    if len(delimiter) != 1 or len(quotechar) != 1:
        raise ValueError("delimiter and quotechar must be single characters")
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")

    records: list[tuple[int, list[str]]] = []
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar)
    previous_line = 0
    for row in reader:
        end_line = reader.line_num
        start_line = previous_line + 1
        previous_line = end_line
        if row:  # csv yields [] for blank lines; they carry no data.
            records.append((start_line, row))

    dialect = {"delimiter": delimiter, "quotechar": quotechar}
    if not records:
        return {
            "dialect": dialect,
            "header_line": None,
            "column_count": 0,
            "row_count": 0,
            "profiled_row_count": 0,
            "null_threshold": null_threshold,
            "duplicate_headers": [],
            "ragged_rows": [],
            "high_null_columns": [],
            "type_drift": [],
            "columns": [],
        }

    header_line, header = records[0]
    data = records[1:]
    width = len(header)

    duplicate_headers = []
    for name in sorted({n for n in header if header.count(n) > 1}):
        duplicate_headers.append(
            {
                "name": name,
                "line": header_line,
                "indexes": [i for i, h in enumerate(header) if h == name],
            }
        )

    ragged_rows = []
    clean_rows: list[tuple[int, list[str]]] = []
    for line, row in data:
        if len(row) != width:
            ragged_rows.append({"line": line, "expected": width, "found": len(row)})
        else:
            clean_rows.append((line, [cell.strip() for cell in row]))

    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    high_null: list[str] = []
    profiled = len(clean_rows)

    for index, name in enumerate(header):
        cells = [(line, row[index]) for line, row in clean_rows]
        present = [(line, value) for line, value in cells if value != ""]
        labels = [_classify(value) for _, value in present]
        chosen = _choose_type(labels)

        conforming_values = []
        for (line, value), label in zip(present, labels):
            if _conforms(label, chosen):
                conforming_values.append(value)
            else:
                type_drift.append(
                    {
                        "line": line,
                        "column": name,
                        "index": index,
                        "value": value,
                        "expected": chosen,
                        "found": label,
                    }
                )

        null_count = profiled - len(present)
        null_rate = round(null_count / profiled, 6) if profiled else 0.0
        if profiled and null_rate >= null_threshold:
            high_null.append(name)

        minimum, maximum = _bounds(conforming_values, chosen)
        columns.append(
            {
                "index": index,
                "name": name,
                "type": chosen,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in present}),
                "min": minimum,
                "max": maximum,
            }
        )

    return {
        "dialect": dialect,
        "header_line": header_line,
        "column_count": width,
        "row_count": len(data),
        "profiled_row_count": profiled,
        "null_threshold": null_threshold,
        "duplicate_headers": duplicate_headers,
        "ragged_rows": ragged_rows,
        "high_null_columns": high_null,
        "type_drift": type_drift,
        "columns": columns,
    }
