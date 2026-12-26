"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the stdlib :mod:`csv` module and
returns a plain, JSON-serializable report:

* ``dialect`` -- the delimiter used (sniffed unless given explicitly);
* ``columns`` -- one profile per header column, in column order, with the
  inferred type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  null count and rate, distinct count and min/max bounds;
* ``anomalies`` -- ragged rows, duplicate header names, high-null columns and
  type-drift cells, each carrying the exact 1-based line on which its record
  starts, sorted by line, kind and column index.

The first non-blank record is the header.  Blank lines are skipped.  Cells are
stripped of surrounding whitespace; empty cells and the tokens ``NA``,
``N/A``, ``null`` and ``none`` (case-insensitive) count as null, as do cells
missing from short rows.  Extra cells in long rows are not profiled.

A column's type is its most common value type, with integers promoted to
``float`` when floats are present; ties go to the earlier type in
:data:`TYPES`.  Non-null values that do not conform to the column type are
reported as type drift, and min/max are computed over conforming values only.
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
TYPES = (INT, FLOAT, BOOL, ISO_DATE, STRING)

RAGGED_ROW = "ragged_row"
DUPLICATE_HEADER = "duplicate_header"
HIGH_NULL = "high_null"
TYPE_DRIFT = "type_drift"
_KIND_ORDER = {DUPLICATE_HEADER: 0, HIGH_NULL: 1, RAGGED_ROW: 2, TYPE_DRIFT: 3}

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_LINES = 50
_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
_BOOL_TOKENS = {"true": True, "false": False}
_INT_RE = re.compile(r"[+-]?\d+")
# Bare digits are only a float when an exponent follows.
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def infer_value_type(value: str) -> str:
    """Return the type name of a single non-null cell value."""
    value = value.strip()
    if value.lower() in _BOOL_TOKENS:
        return BOOL
    if _INT_RE.fullmatch(value):
        return INT
    if _FLOAT_RE.fullmatch(value):
        return FLOAT
    if _ISO_DATE_RE.fullmatch(value) and _is_valid_date(value):
        return ISO_DATE
    return STRING


def sniff_delimiter(text: str) -> str:
    """Guess the delimiter among ``, ; TAB |``, defaulting to a comma."""
    sample = "\n".join(text.splitlines()[:_SNIFF_LINES])
    try:
        return csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    A column is flagged as high-null when its null rate is strictly greater
    than ``high_null_threshold`` (a fraction between 0 and 1).
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter = sniff_delimiter(text)

    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    (header_line, header), *rows = records
    width = len(header)
    anomalies = _duplicate_headers(header, header_line)
    cells: list[list[tuple[int, str]]] = [[] for _ in header]
    for line, row in rows:
        if len(row) != width:
            anomalies.append(
                {"kind": RAGGED_ROW, "line": line, "expected": width, "actual": len(row)}
            )
        for index in range(width):
            value = row[index].strip() if index < len(row) else ""
            cells[index].append((line, value))

    columns = []
    for index, name in enumerate(header):
        column, column_anomalies = _profile_column(
            index, name.strip(), cells[index], header_line, high_null_threshold
        )
        columns.append(column)
        anomalies.extend(column_anomalies)
    anomalies.sort(
        key=lambda a: (a["line"], _KIND_ORDER[a["kind"]], a.get("index", -1))
    )

    report.update(
        header_line=header_line,
        row_count=len(rows),
        columns=columns,
        anomalies=anomalies,
    )
    return report


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for row in reader:
        if row:
            records.append((previous_end + 1, row))
        previous_end = reader.line_num
    return records


def _duplicate_headers(header: list[str], line: int) -> list[dict[str, Any]]:
    first_seen: dict[str, int] = {}
    anomalies = []
    for index, raw_name in enumerate(header):
        name = raw_name.strip()
        if name in first_seen:
            anomalies.append(
                {
                    "kind": DUPLICATE_HEADER,
                    "line": line,
                    "column": name,
                    "index": index,
                    "first_index": first_seen[name],
                }
            )
        else:
            first_seen[name] = index
    return anomalies


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    header_line: int,
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    null_lines = [line for line, value in cells if _is_null(value)]
    present = [
        (line, value, infer_value_type(value))
        for line, value in cells
        if not _is_null(value)
    ]
    type_counts = Counter(kind for _, _, kind in present)
    column_type = _column_type(type_counts)
    bounds = [
        _coerce(value, column_type)
        for _, value, kind in present
        if _conforms(kind, column_type)
    ]
    null_rate = round(len(null_lines) / len(cells), 6) if cells else 0.0

    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "type_counts": {t: type_counts[t] for t in TYPES if type_counts[t]},
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({value for _, value, _ in present}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }

    anomalies: list[dict[str, Any]] = []
    if cells and null_rate > high_null_threshold:
        anomalies.append(
            {
                "kind": HIGH_NULL,
                "line": header_line,
                "column": name,
                "index": index,
                "null_rate": null_rate,
                "null_lines": null_lines,
            }
        )
    for line, value, kind in present:
        if not _conforms(kind, column_type):
            anomalies.append(
                {
                    "kind": TYPE_DRIFT,
                    "line": line,
                    "column": name,
                    "index": index,
                    "expected": column_type,
                    "actual": kind,
                    "value": value,
                }
            )
    return profile, anomalies


def _column_type(type_counts: Counter[str]) -> str:
    if not type_counts:
        return STRING
    merged = Counter(type_counts)
    if FLOAT in merged:
        merged[FLOAT] += merged.pop(INT, 0)
    return max(merged, key=lambda t: (merged[t], -TYPES.index(t)))


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == INT and column_type == FLOAT)


def _coerce(value: str, column_type: str) -> Any:
    if column_type == INT:
        return int(value)
    if column_type == FLOAT:
        return float(value)
    if column_type == BOOL:
        return _BOOL_TOKENS[value.lower()]
    return value


def _is_null(value: str) -> bool:
    return value.lower() in _NULL_TOKENS


def _is_valid_date(value: str) -> bool:
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True
