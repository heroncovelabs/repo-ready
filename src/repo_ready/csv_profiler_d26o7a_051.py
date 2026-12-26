"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the stdlib :mod:`csv` module only and
returns a deterministic, JSON-serializable report:

* ``dialect`` -- the delimiter and quote character used for parsing (sniffed
  among ``, ; TAB |`` unless given explicitly, falling back to ``,``).
* ``columns`` -- one entry per header cell, in header order, with the inferred
  type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``; ``None`` when
  the column holds no non-null values), null count and rate, distinct count
  and min/max bounds.
* ``anomalies`` -- duplicate header names, ragged rows, high-null columns and
  type-drift cells.

The first non-blank record is the header.  Blank lines are skipped.  Every
line number is the 1-based physical line on which the record starts, so
quoted fields spanning several lines are attributed to their first line.
Cells missing from short rows count as nulls; extra cells in long rows are
ignored for profiling but reported as ragged.

A column's type is the most common type among its non-null values (ints and
floats are pooled as ``float`` when both occur; ties go to the earlier type in
:data:`TYPE_ORDER`).  Non-null values incompatible with that type are reported
as type drift and excluded from the min/max bounds.  ``string`` accepts any
value, so string columns never drift.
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

DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
SNIFF_DELIMITERS = ",;\t|"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_SNIFF_SAMPLE_CHARS = 65536
_BOOL_TOKENS = {"true": True, "false": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+)")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str:
    """Return the most specific type name for a single non-null cell value."""
    token = value.strip()
    if token.lower() in _BOOL_TOKENS:
        return BOOL
    if _INT_RE.fullmatch(token):
        return INT
    if _FLOAT_RE.fullmatch(token):
        return FLOAT
    if _ISO_DATE_RE.fullmatch(token):
        try:
            date.fromisoformat(token)
        except ValueError:
            return STRING
        return ISO_DATE
    return STRING


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``null_tokens`` are compared case-insensitively against stripped cells.
    A column is flagged as high-null when its null rate is at least
    ``high_null_threshold`` and the file has at least one data row.
    """
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    quotechar = '"'
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar
    )
    records = _read_records(reader)

    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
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
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    names = [cell.strip() for cell in header]
    width = len(names)
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    anomalies["duplicate_headers"] = _duplicate_headers(names, header_line)
    anomalies["ragged_rows"] = [
        {"line": line, "expected": width, "actual": len(row)}
        for line, row in rows
        if len(row) != width
    ]

    lowered_nulls = frozenset(token.lower() for token in null_tokens)
    for index, name in enumerate(names):
        cells = [
            (line, row[index] if index < len(row) else "") for line, row in rows
        ]
        column, drift = _profile_column(index, name, cells, lowered_nulls)
        report["columns"].append(column)
        anomalies["type_drift"].extend(drift)
        if rows and column["null_rate"] >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {
                    "column": name,
                    "column_index": index + 1,
                    "null_rate": column["null_rate"],
                }
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["column_index"]))
    return report


def _sniff_delimiter(text: str) -> str:
    sample = text[:_SNIFF_SAMPLE_CHARS]
    try:
        return csv.Sniffer().sniff(sample, delimiters=SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(reader: Any) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with their 1-based starting line."""
    records = []
    previous_end = 0
    for row in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if row:
            records.append((start, row))
    return records


def _duplicate_headers(names: list[str], line: int) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index + 1)
    return [
        {"name": name, "line": line, "column_indexes": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    null_tokens: frozenset[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    values = [
        (line, raw.strip(), classify_value(raw))
        for line, raw in cells
        if raw.strip().lower() not in null_tokens
    ]
    null_count = len(cells) - len(values)
    inferred = _infer_type(Counter(kind for _, _, kind in values))

    bounds = []
    drift = []
    for line, token, kind in values:
        if _is_compatible(kind, inferred):
            bounds.append(_coerce(token, inferred))
        else:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "column_index": index + 1,
                    "expected": inferred,
                    "actual": kind,
                    "value": token,
                }
            )

    column = {
        "index": index + 1,
        "name": name,
        "inferred_type": inferred,
        "null_count": null_count,
        "null_rate": round(null_count / len(cells), 6) if cells else 0.0,
        "distinct_count": len({token for _, token, _ in values}),
        "min": _to_json(min(bounds)) if bounds else None,
        "max": _to_json(max(bounds)) if bounds else None,
    }
    return column, drift


def _infer_type(counts: Counter[str]) -> str | None:
    if not counts:
        return None
    if counts[INT] and counts[FLOAT]:
        counts[FLOAT] += counts.pop(INT)
    return max(TYPE_ORDER, key=lambda kind: (counts[kind], -TYPE_ORDER.index(kind)))


def _is_compatible(kind: str, inferred: str | None) -> bool:
    return kind == inferred or inferred == STRING or (kind == INT and inferred == FLOAT)


def _coerce(token: str, kind: str | None) -> Any:
    if kind == INT:
        return int(token)
    if kind == FLOAT:
        return float(token)
    if kind == BOOL:
        return _BOOL_TOKENS[token.lower()]
    if kind == ISO_DATE:
        return date.fromisoformat(token)
    return token


def _to_json(value: Any) -> Any:
    return value.isoformat() if isinstance(value, date) else value
