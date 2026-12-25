"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib ``csv`` module and returns a
JSON-serializable report:

- ``dialect``: the delimiter and quote character used for parsing (sniffed
  from ``,``, ``;``, tab and ``|`` unless a delimiter is given);
- ``columns``: one profile per header column, in header order, with the
  inferred type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  null count and rate, distinct non-null count, and min/max bounds;
- ``anomalies``: duplicate header names, ragged rows, high-null columns and
  type-drift cells, each with exact 1-based physical line numbers.

A column's type is the most common type among its non-null cells (ties go to
the earlier type in ``TYPE_ORDER``); ints count as floats when a column holds
both. Cells whose type does not fit the column type are reported as type
drift and excluded from the min/max bounds. Every value fits a ``string``
column, and an all-null column is typed ``string`` with no bounds. Missing
cells in short rows count as nulls; extra cells in long rows are ignored.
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
TYPE_ORDER: tuple[str, ...] = (INT, FLOAT, BOOL, ISO_DATE, STRING)

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
BOOL_TOKENS = {"true": True, "false": False, "yes": True, "no": False}
CANDIDATE_DELIMITERS = ",;\t|"
SNIFF_SAMPLE_CHARS = 65536
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+(\.\d*)?[eE][+-]?\d+)")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def infer_value_type(value: str) -> str:
    """Return the type name of a single non-null cell."""
    text = value.strip()
    if _INT_RE.fullmatch(text):
        return INT
    if _FLOAT_RE.fullmatch(text):
        return FLOAT
    if text.lower() in BOOL_TOKENS:
        return BOOL
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return STRING
        return ISO_DATE
    return STRING


def _fits(value_type: str, column_type: str) -> bool:
    if column_type == STRING or value_type == column_type:
        return True
    return column_type == FLOAT and value_type == INT


def _convert(text: str, column_type: str) -> Any:
    if column_type == INT:
        return int(text)
    if column_type == FLOAT:
        return float(text)
    if column_type == BOOL:
        return BOOL_TOKENS[text.lower()]
    # ISO dates order correctly as strings and stay JSON-serializable.
    return text


def _column_type(types: list[str]) -> str:
    counts = Counter(types)
    if not counts:
        return STRING
    if counts[INT] and counts[FLOAT]:
        counts[FLOAT] += counts.pop(INT)
    return max(TYPE_ORDER, key=lambda name: (counts[name], -TYPE_ORDER.index(name)))


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:SNIFF_SAMPLE_CHARS], delimiters=CANDIDATE_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Parse ``text`` into ``(start_line, cells)`` pairs, skipping blank lines.

    A blank line is empty or whitespace-only; a row of empty cells such as
    ``,,`` is kept as a row of nulls.
    """
    reader = csv.reader(io.StringIO(text), delimiter=delimiter, quotechar='"')
    records = []
    next_line = 1
    for row in reader:
        start_line = next_line
        next_line = reader.line_num + 1
        if len(row) > 1 or (row and row[0].strip()):
            records.append((start_line, row))
    return records


def _empty_report(delimiter: str) -> dict[str, Any]:
    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "duplicate_headers": [],
            "ragged_rows": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank record is the header.

    Columns whose null rate is strictly above ``high_null_threshold`` are
    reported as high-null. Null rates are rounded to six decimal places.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text) if text.strip() else ","
    report = _empty_report(delimiter)
    records = _read_records(text, delimiter)
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name.strip(), []).append(index + 1)
    for name, found in positions.items():
        if len(found) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "positions": found, "line": header_line}
            )

    for line, row in rows:
        if len(row) != width:
            anomalies["ragged_rows"].append({"line": line, "expected": width, "actual": len(row)})

    for index, name in enumerate(header):
        cells = [(line, row[index].strip() if index < len(row) else "") for line, row in rows]
        present = [(line, cell, infer_value_type(cell)) for line, cell in cells if not is_null(cell)]
        column_type = _column_type([value_type for _, _, value_type in present])
        null_count = len(cells) - len(present)
        null_rate = round(null_count / len(cells), 6) if cells else 0.0

        bounded = []
        for line, cell, value_type in present:
            if _fits(value_type, column_type):
                bounded.append(_convert(cell, column_type))
            else:
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "column": name,
                        "position": index + 1,
                        "expected": column_type,
                        "actual": value_type,
                        "value": cell,
                    }
                )

        report["columns"].append(
            {
                "name": name,
                "position": index + 1,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({cell for _, cell, _ in present}),
                "min": min(bounded) if bounded else None,
                "max": max(bounded) if bounded else None,
            }
        )
        if null_rate > high_null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "position": index + 1, "null_rate": null_rate}
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["position"]))
    return report
