"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the stdlib :mod:`csv` module and
returns a plain ``dict`` report that is JSON-serializable and deterministic
for a given input:

* ``dialect`` -- the delimiter used (sniffed from ``,``, ``;``, tab and ``|``
  unless given explicitly; comma when sniffing fails).
* ``columns`` -- one entry per header column, in header order, with the
  inferred type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  null count and rate, distinct non-null value count and min/max bounds.
* ``anomalies`` -- ragged rows, duplicate header names, high-null columns and
  type-drift cells, sorted by line, column index and kind.

The first non-blank record is the header.  Line numbers are 1-based physical
lines of the input; a record spanning several lines (quoted newlines) is
reported at the line it starts on.  Blank lines are skipped.  Cells missing
from short rows count as nulls; extra cells in long rows are ignored.

A column's type is its dominant value type: the type held by most non-null
cells, where ``int`` cells also count towards ``float`` when any ``float``
cell is present.  Ties go to the earlier type in :data:`TYPES`.  Non-null
cells that do not fit the column type are reported as ``type_drift`` and are
excluded from the min/max bounds.
"""

from __future__ import annotations

import csv
import io
import math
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

DEFAULT_NULL_THRESHOLD = 0.5

_CANDIDATE_DELIMITERS = ",;\t|"
_DEFAULT_DELIMITER = ","
_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
_BOOL_TOKENS = {"true": True, "false": False}
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def is_null(value: str) -> bool:
    """Return True when ``value`` is an empty or conventional null token."""
    return value.strip().lower() in _NULL_TOKENS


def infer_value_type(value: str) -> str:
    """Return the narrowest type name in :data:`TYPES` that fits ``value``."""
    text = value.strip()
    if _INT_RE.match(text):
        return INT
    if _FLOAT_RE.match(text) and math.isfinite(float(text)):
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


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    Columns whose null rate is strictly above ``null_threshold`` are reported
    as ``high_null``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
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

    header_line, header = records[0]
    rows = records[1:]
    names = [name.strip() for name in header]
    anomalies = _duplicate_header_anomalies(names, header_line)
    anomalies.extend(_ragged_row_anomalies(rows, len(names)))

    columns = []
    for index, name in enumerate(names):
        cells = [
            (line, row[index] if index < len(row) else "") for line, row in rows
        ]
        column, column_anomalies = _profile_column(
            index, name, cells, header_line, null_threshold
        )
        columns.append(column)
        anomalies.extend(column_anomalies)

    # Row-level anomalies (no column) sort before cell-level ones on a line.
    anomalies.sort(
        key=lambda a: (
            a["line"],
            -1 if a["column_index"] is None else a["column_index"],
            a["kind"],
        )
    )
    report.update(
        header_line=header_line,
        row_count=len(rows),
        columns=columns,
        anomalies=anomalies,
    )
    return report


def _sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:20])
    try:
        return csv.Sniffer().sniff(sample, delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return _DEFAULT_DELIMITER


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with the 1-based line they start on."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    start_line = 1
    for row in reader:
        if any(cell.strip() for cell in row):
            records.append((start_line, row))
        start_line = reader.line_num + 1
    return records


def _duplicate_header_anomalies(
    names: list[str], header_line: int
) -> list[dict[str, Any]]:
    first_index: dict[str, int] = {}
    anomalies = []
    for index, name in enumerate(names):
        if name in first_index:
            anomalies.append(
                {
                    "kind": DUPLICATE_HEADER,
                    "line": header_line,
                    "column_index": index,
                    "column": name,
                    "detail": f"duplicates column {first_index[name]}",
                }
            )
        else:
            first_index[name] = index
    return anomalies


def _ragged_row_anomalies(
    rows: list[tuple[int, list[str]]], width: int
) -> list[dict[str, Any]]:
    return [
        {
            "kind": RAGGED_ROW,
            "line": line,
            "column_index": None,
            "column": None,
            "detail": f"expected {width} fields, found {len(row)}",
        }
        for line, row in rows
        if len(row) != width
    ]


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    header_line: int,
    null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    typed = [
        (line, value.strip(), infer_value_type(value))
        for line, value in cells
        if not is_null(value)
    ]
    column_type = _dominant_type(Counter(kind for _, _, kind in typed))
    null_count = len(cells) - len(typed)
    null_rate = round(null_count / len(cells), 6) if cells else 0.0

    anomalies = []
    bounded = []
    for line, value, kind in typed:
        if _fits(kind, column_type):
            bounded.append(_coerce(value, column_type))
        else:
            anomalies.append(
                {
                    "kind": TYPE_DRIFT,
                    "line": line,
                    "column_index": index,
                    "column": name,
                    "detail": f"expected {column_type}, found {kind}",
                }
            )
    if null_rate > null_threshold:
        anomalies.append(
            {
                "kind": HIGH_NULL,
                "line": header_line,
                "column_index": index,
                "column": name,
                "detail": f"null rate {null_rate} exceeds {null_threshold}",
            }
        )

    column = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value, _ in typed}),
        "min": min(bounded) if bounded else None,
        "max": max(bounded) if bounded else None,
    }
    return column, anomalies


def _dominant_type(counts: Counter[str]) -> str:
    if not counts:
        return STRING
    if counts[FLOAT]:
        counts[FLOAT] += counts.pop(INT, 0)
    return max(TYPES, key=lambda kind: (counts[kind], -TYPES.index(kind)))


def _fits(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == INT and column_type == FLOAT)


def _coerce(value: str, column_type: str) -> Any:
    """Convert ``value`` to a JSON-serializable, comparable bound."""
    if column_type == INT:
        return int(value)
    if column_type == FLOAT:
        return float(value)
    if column_type == BOOL:
        return _BOOL_TOKENS[value.lower()]
    return value
