"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

The first non-blank record is the header; every later non-blank record is a
data row.  Blank lines are skipped but still counted, so every reported line
number is the exact 1-based physical line on which a record starts (a quoted
field spanning several lines is reported at its first line).

Dialect
-------
Unless a ``delimiter`` is given, it is chosen among ``,``, ``\\t``, ``;`` and
``|`` as the one that splits the header record into the most fields; ties are
broken in that candidate order.

Columns
-------
Each cell is stripped of surrounding whitespace.  Empty cells, the tokens in
:data:`NULL_TOKENS` (case-insensitive) and cells missing from short rows are
nulls.  Every other cell is classified, in this order, as ``bool``
(``true``/``false``), ``int``, ``float`` (finite decimal or exponent
notation), ``iso_date`` (``YYYY-MM-DD``) or ``string``.

A column's ``type`` is its most common cell type, where ``int`` cells count as
``float`` once the column holds any ``float`` cell; ties go to the earlier
type in :data:`TYPES`.  An all-null column is ``string``.  ``min`` and
``max`` cover the cells that conform to the column type (numbers for numeric
columns, ISO strings for dates, booleans for ``bool``) and are ``None`` when
there are none.  ``distinct_count`` counts distinct non-null cell values and
``null_rate`` is ``nulls / row_count`` rounded to six decimals.

Anomalies
---------
``ragged_row``
    A data row whose field count differs from the header's.  Extra fields are
    ignored for profiling.
``duplicate_header``
    A header name used by more than one column (reported on the header line).
``high_null_column``
    A column whose ``null_rate`` exceeds ``null_threshold`` (reported on the
    header line, with the lines of its null cells in ``null_lines``).
``type_drift``
    A non-null cell whose type does not conform to its column's type.

Columns are listed in header order and anomalies are sorted by line, column
index and kind, so reports are deterministic and JSON-serializable.  Only the
Python standard library is used.
"""

import csv
import datetime
import io
import math
import re
from collections import Counter

__all__ = ["DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
DELIMITERS = (",", "\t", ";", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOLS = {"true": True, "false": False}


def _classify(value: str) -> str | None:
    """Return the type of a stripped cell, or ``None`` if it is null."""
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in _BOOLS:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or (cell_type == "int" and column_type == "float")


def _convert(value: str, column_type: str) -> object:
    """Convert a conforming cell to the value used for ``min``/``max``."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOLS[value.lower()]
    return value


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with their 1-based starting line."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    next_line = 1
    for row in reader:
        if row:
            records.append((next_line, row))
        next_line = reader.line_num + 1
    return records


def _sniff_delimiter(text: str) -> str:
    def header_width(delimiter: str) -> int:
        records = _records(text, delimiter)
        return len(records[0][1]) if records else 0

    return max(DELIMITERS, key=lambda d: (header_width(d), -DELIMITERS.index(d)))


def _column_type(type_counts: Counter[str]) -> str:
    if not type_counts:
        return "string"
    counts = Counter(type_counts)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    return min(counts, key=lambda t: (-counts[t], TYPES.index(t)))


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report holds ``dialect`` (``delimiter`` and ``header_line``),
    ``row_count``, ``columns`` in header order and sorted ``anomalies``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _records(text, delimiter)
    if not records:
        return {
            "dialect": {"delimiter": delimiter, "header_line": None},
            "row_count": 0,
            "columns": [],
            "anomalies": [],
        }

    header_line, header = records[0]
    names = [name.strip() for name in header]
    rows = records[1:]
    anomalies: list[dict] = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "column": indexes[0],
                 "name": name, "columns": indexes}
            )

    # cells[i] holds (line, stripped value, type or None) for column i.
    cells: list[list[tuple[int, str, str | None]]] = [[] for _ in names]
    for line, row in rows:
        if len(row) != len(names):
            anomalies.append(
                {"kind": "ragged_row", "line": line, "column": None,
                 "expected": len(names), "actual": len(row)}
            )
        for index in range(len(names)):
            value = row[index].strip() if index < len(row) else ""
            cells[index].append((line, value, _classify(value)))

    columns = []
    for index, name in enumerate(names):
        column_cells = cells[index]
        present = [(line, value, t) for line, value, t in column_cells if t is not None]
        null_lines = [line for line, _, t in column_cells if t is None]
        column_type = _column_type(Counter(t for _, _, t in present))
        bounds = [_convert(value, column_type) for _, value, t in present
                  if _conforms(t, column_type)]
        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if null_rate > null_threshold:
            anomalies.append(
                {"kind": "high_null_column", "line": header_line, "column": index,
                 "name": name, "null_rate": null_rate, "null_lines": null_lines}
            )
        for line, value, t in present:
            if not _conforms(t, column_type):
                anomalies.append(
                    {"kind": "type_drift", "line": line, "column": index, "name": name,
                     "expected": column_type, "actual": t, "value": value}
                )

    anomalies.sort(
        key=lambda a: (a["line"], -1 if a["column"] is None else a["column"], a["kind"])
    )
    return {
        "dialect": {"delimiter": delimiter, "header_line": header_line},
        "row_count": len(rows),
        "columns": columns,
        "anomalies": anomalies,
    }
