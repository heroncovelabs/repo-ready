"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the stdlib :mod:`csv` module and
returns a plain ``dict`` report that is JSON-serializable and deterministic:
columns appear in header order and anomalies in a fixed order (header
anomalies, then row anomalies by line, then column anomalies by position).

Each column gets an inferred type (``int``, ``float``, ``bool``, ``iso_date``
or ``string``), null count and rate, distinct count and min/max bounds.  The
inferred type is the most common type among non-null values, with ``int``
widened to ``float`` when both occur; values of any other type are reported
as ``type_drift`` anomalies.  Ragged rows, duplicate header names and columns
whose null rate exceeds a threshold are reported too.  Line numbers are
1-based physical lines of the input; a record spanning several lines (quoted
newlines) is reported at the line where it starts.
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

TYPE_ORDER = (INT, FLOAT, BOOL, ISO_DATE, STRING)
DEFAULT_NULL_THRESHOLD = 0.5

_DELIMITER_CANDIDATES = (",", ";", "\t", "|")
_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
_BOOL_TOKENS = {"true": True, "false": False, "yes": True, "no": False}
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def is_null(value: str) -> bool:
    """Return True when ``value`` is an empty or conventional null token."""
    return value.strip().lower() in _NULL_TOKENS


def classify_value(value: str) -> str:
    """Return the type name of a single non-null cell value."""
    text = value.strip()
    if _INT_RE.match(text):
        return INT
    if _FLOAT_RE.match(text):
        return FLOAT
    if text.lower() in _BOOL_TOKENS:
        return BOOL
    if _ISO_DATE_RE.match(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return STRING
        return ISO_DATE
    return STRING


def detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter occurring most often in the first line.

    Ties are broken by candidate order (``,``, ``;``, tab, ``|``); a line
    without any candidate falls back to ``,``.
    """
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    best = max(_DELIMITER_CANDIDATES, key=first_line.count)
    return best if first_line.count(best) else ","


def _convert(value: str, column_type: str) -> Any:
    text = value.strip()
    if column_type == INT:
        return int(text)
    if column_type == FLOAT:
        return float(text)
    if column_type == BOOL:
        return _BOOL_TOKENS[text.lower()]
    return text


def _infer_type(type_counts: Counter[str]) -> str:
    if not type_counts:
        return STRING
    if INT in type_counts and FLOAT in type_counts:
        type_counts = Counter(type_counts)
        type_counts[FLOAT] += type_counts.pop(INT)
    return max(TYPE_ORDER, key=lambda name: (type_counts[name], -TYPE_ORDER.index(name)))


def _is_compatible(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type == INT and column_type == FLOAT)


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields and any(field.strip() for field in fields):
            records.append((start_line, fields))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank record is the header.

    ``delimiter`` defaults to :func:`detect_delimiter`.  A column is reported
    as ``high_null`` when its null rate is strictly above ``null_threshold``.
    Cells missing from short rows count as nulls; extra cells are ignored.
    """
    if delimiter is None:
        delimiter = detect_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": [],
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    report["header"] = list(header)
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    header_anomalies = []
    row_anomalies = []
    column_anomalies = []

    positions_by_name: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions_by_name.setdefault(name, []).append(position)
    for name, positions in positions_by_name.items():
        if len(positions) > 1:
            header_anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "positions": positions,
                }
            )

    cell_types: list[list[tuple[int, str, str] | None]] = []
    for line, fields in rows:
        if len(fields) != width:
            row_anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected_fields": width,
                    "actual_fields": len(fields),
                }
            )
        padded = (fields + [""] * width)[:width]
        cell_types.append(
            [None if is_null(value) else (line, value, classify_value(value)) for value in padded]
        )

    row_count = len(rows)
    for index, name in enumerate(header):
        cells = [row[index] for row in cell_types if row[index] is not None]
        type_counts = Counter(value_type for _, _, value_type in cells)
        column_type = _infer_type(type_counts)
        null_count = row_count - len(cells)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        compatible = []
        for line, value, value_type in cells:
            if _is_compatible(value_type, column_type):
                compatible.append(_convert(value, column_type))
            else:
                row_anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "position": index + 1,
                        "expected_type": column_type,
                        "actual_type": value_type,
                        "value": value,
                    }
                )
        report["columns"].append(
            {
                "position": index + 1,
                "name": name,
                "type": column_type,
                "type_counts": {t: type_counts[t] for t in TYPE_ORDER if type_counts[t]},
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value.strip() for _, value, _ in cells}),
                "min": min(compatible) if compatible else None,
                "max": max(compatible) if compatible else None,
            }
        )
        if null_rate > null_threshold:
            column_anomalies.append(
                {
                    "kind": "high_null",
                    "line": header_line,
                    "column": name,
                    "position": index + 1,
                    "null_rate": null_rate,
                }
            )

    # Ragged-row anomalies carry no position, so they sort first on their line.
    row_anomalies.sort(key=lambda anomaly: (anomaly["line"], anomaly.get("position", 0)))
    report["anomalies"] = header_anomalies + row_anomalies + column_anomalies
    return report
