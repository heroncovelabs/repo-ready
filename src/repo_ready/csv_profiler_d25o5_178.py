"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the stdlib :mod:`csv` module and
returns a deterministic, JSON-serializable report.  The first non-blank record
is the header; every later record is a data row.

Each column gets an inferred type (``int``, ``float``, ``bool``, ``iso_date``
or ``string``), its null count and rate, the number of distinct non-null
values and the min/max bounds of those values.  A column whose non-null values
are all ints or floats is ``float``; any other mix of types is ``string``.

Anomalies are reported with exact 1-based physical line numbers (for a record
spanning several lines, the line it starts on):

* ``duplicate_headers`` - header names used by more than one column;
* ``ragged_rows`` - data rows whose field count differs from the header's;
  missing cells count as nulls and extra cells are ignored when profiling;
* ``high_null_columns`` - columns whose null rate reaches the threshold;
* ``type_drift`` - cells whose type differs from the column's dominant type.

Blank lines are skipped.  Cell values are compared after stripping
surrounding whitespace; empty cells and ``NA``/``N/A``/``NULL``/``None``
(case-insensitive) are nulls.  Cell values are never copied into anomalies.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

INT = "int"
FLOAT = "float"
BOOL = "bool"
ISO_DATE = "iso_date"
STRING = "string"

# Tie-break order when two types are equally common in a column.
_TYPE_ORDER = (INT, FLOAT, BOOL, ISO_DATE, STRING)

_DELIMITER_CANDIDATES = (",", ";", "\t", "|")
_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
_BOOL_TOKENS = {"true": True, "false": False}
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def detect_delimiter(text: str) -> str:
    """Return the candidate delimiter occurring most often in the first line.

    Ties go to the earlier candidate in ``, ; TAB |``; ``,`` is the default.
    """
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    counts = [first_line.count(candidate) for candidate in _DELIMITER_CANDIDATES]
    best = max(counts, default=0)
    if best == 0:
        return ","
    return _DELIMITER_CANDIDATES[counts.index(best)]


def is_null(value: str) -> bool:
    """Return True when a stripped cell value represents a missing value."""
    return value.lower() in _NULL_TOKENS


def infer_value_type(value: str) -> str:
    """Return the type name of a single non-null, stripped cell value."""
    if _INT_RE.fullmatch(value):
        return INT
    if _FLOAT_RE.fullmatch(value):
        return FLOAT
    if value.lower() in _BOOL_TOKENS:
        return BOOL
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return STRING
        return ISO_DATE
    return STRING


def _convert(value: str, type_name: str) -> Any:
    if type_name == INT:
        return int(value)
    if type_name == FLOAT:
        return float(value)
    if type_name == BOOL:
        return _BOOL_TOKENS[value.lower()]
    return value  # ISO dates order correctly as strings


def _dominant_type(types: list[str]) -> str | None:
    counts = Counter(FLOAT if t == INT and FLOAT in types else t for t in types)
    if not counts:
        return None
    return min(counts, key=lambda t: (-counts[t], _TYPE_ORDER.index(t)))


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if not any(field.strip() for field in fields) and len(fields) <= 1:
            continue
        records.append((start_line, fields))
    return records


def _profile_column(
    position: int,
    name: str,
    cells: list[tuple[int, str]],
    null_threshold: float,
    anomalies: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    null_lines = [line for line, value in cells if is_null(value)]
    typed = [
        (line, value, infer_value_type(value))
        for line, value in cells
        if not is_null(value)
    ]
    dominant = _dominant_type([t for _, _, t in typed])

    column_type = dominant or STRING
    for line, _, value_type in typed:
        widened = FLOAT if value_type == INT and dominant == FLOAT else value_type
        if widened != dominant:
            column_type = STRING
            anomalies["type_drift"].append(
                {
                    "line": line,
                    "position": position,
                    "column": name,
                    "expected": dominant,
                    "actual": value_type,
                }
            )

    values = [_convert(value, column_type) for _, value, _ in typed]
    null_rate = round(len(null_lines) / len(cells), 6) if cells else 0.0
    if cells and null_rate >= null_threshold:
        anomalies["high_null_columns"].append(
            {
                "position": position,
                "column": name,
                "null_rate": null_rate,
                "lines": null_lines,
            }
        )
    return {
        "position": position,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({value for _, value, _ in typed}),
        "min": min(values, default=None),
        "max": max(values, default=None),
    }


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` defaults to :func:`detect_delimiter`.  A column is reported
    in ``high_null_columns`` when its null rate is at least ``null_threshold``.
    Columns appear in header order; anomaly lists are sorted by line, then
    column position.
    """
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")
    text = text.removeprefix(_BOM)
    delimiter = delimiter or detect_delimiter(text)
    anomalies: dict[str, list[dict[str, Any]]] = {
        "duplicate_headers": [],
        "ragged_rows": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }

    records = _read_records(text, delimiter)
    if not records:
        return report
    (header_line, raw_header), rows = records[0], records[1:]
    header = [name.strip() for name in raw_header]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(fields)}
            )

    for index, name in enumerate(header):
        cells = [
            (line, fields[index].strip() if index < len(fields) else "")
            for line, fields in rows
        ]
        report["columns"].append(
            _profile_column(index + 1, name, cells, null_threshold, anomalies)
        )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["position"]))
    return report
