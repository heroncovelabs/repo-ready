"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the stdlib :mod:`csv` module and
returns a plain ``dict`` report that is JSON-serializable and deterministic:
columns appear in header order and every anomaly list is ordered by line
number (then column position).

Each non-null cell is classified as ``int``, ``float``, ``bool``,
``iso_date`` (``YYYY-MM-DD``) or ``string``.  A column's type is the most
common cell type, with ``int`` cells counted towards ``float`` when both
occur.  Cells whose type does not fit the column type are reported as type
drift.  Line numbers are 1-based physical lines of the input; a record that
spans several lines (quoted newlines) is reported at its first line.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date
from typing import Any

INT = "int"
FLOAT = "float"
BOOL = "bool"
ISO_DATE = "iso_date"
STRING = "string"

# Precedence used to break ties between equally common cell types.
_TYPE_ORDER = (INT, FLOAT, BOOL, ISO_DATE, STRING)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_DEFAULT_DELIMITER = ","
_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_LINES = 20
_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
_BOOL_TOKENS = {"true": True, "false": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def infer_type(value: str) -> str | None:
    """Return the type name of a single cell, or ``None`` for a null cell."""
    value = value.strip()
    if value.lower() in _NULL_TOKENS:
        return None
    if _INT_RE.fullmatch(value):
        return INT
    if _FLOAT_RE.fullmatch(value):
        return FLOAT
    if value.lower() in _BOOL_TOKENS:
        return BOOL
    if _ISO_DATE_RE.fullmatch(value) and _is_valid_date(value):
        return ISO_DATE
    return STRING


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank record is the header.

    ``delimiter`` overrides dialect sniffing.  Columns whose null rate is at
    least ``high_null_threshold`` are reported as high-null.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter = _sniff_delimiter(text)

    records = _read_records(text, delimiter)
    if not records:
        return _report(delimiter, None, 0, [], [], [], [], [])

    header_line, header = records[0]
    names = [name.strip() for name in header]
    rows = records[1:]

    ragged_rows = []
    cells_by_column: list[list[tuple[int, str]]] = [[] for _ in names]
    for line, fields in rows:
        if len(fields) != len(names):
            ragged_rows.append(
                {"line": line, "expected": len(names), "actual": len(fields)}
            )
        for position, cells in enumerate(cells_by_column):
            value = fields[position].strip() if position < len(fields) else ""
            cells.append((line, value))

    columns = []
    high_null_columns = []
    type_drift = []
    for position, (name, cells) in enumerate(zip(names, cells_by_column), 1):
        column, null_lines, drift = _profile_column(position, name, cells)
        columns.append(column)
        type_drift.extend(drift)
        if rows and column["null_rate"] >= high_null_threshold:
            high_null_columns.append(
                {
                    "position": position,
                    "name": name,
                    "null_rate": column["null_rate"],
                    "lines": null_lines,
                }
            )
    type_drift.sort(key=lambda entry: (entry["line"], entry["position"]))

    return _report(
        delimiter,
        header_line,
        len(rows),
        columns,
        ragged_rows,
        _duplicate_headers(names, header_line),
        high_null_columns,
        type_drift,
    )


def _report(
    delimiter: str,
    header_line: int | None,
    row_count: int,
    columns: list[dict[str, Any]],
    ragged_rows: list[dict[str, Any]],
    duplicate_headers: list[dict[str, Any]],
    high_null_columns: list[dict[str, Any]],
    type_drift: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": header_line,
        "row_count": row_count,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null_columns,
            "type_drift": type_drift,
        },
    }


def _sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:_SNIFF_LINES])
    try:
        return csv.Sniffer().sniff(sample, delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return _DEFAULT_DELIMITER


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(first_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    start = 1
    for fields in reader:
        line, start = start, reader.line_num + 1
        if not any(field.strip() for field in fields) and len(fields) <= 1:
            continue
        records.append((line, fields))
    return records


def _profile_column(
    position: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict[str, Any], list[int], list[dict[str, Any]]]:
    typed = [(line, value, infer_type(value)) for line, value in cells]
    null_lines = [line for line, _, kind in typed if kind is None]
    present = [(line, value, kind) for line, value, kind in typed if kind]

    type_counts = {
        kind: sum(1 for _, _, cell_kind in present if cell_kind == kind)
        for kind in _TYPE_ORDER
    }
    column_type = _resolve_type(type_counts)

    drift = []
    bounded = []
    for line, value, kind in present:
        if kind == column_type or (kind == INT and column_type == FLOAT):
            bounded.append(_parse(value, column_type))
        else:
            drift.append(
                {
                    "line": line,
                    "position": position,
                    "name": name,
                    "expected": column_type,
                    "actual": kind,
                }
            )

    column = {
        "position": position,
        "name": name,
        "type": column_type,
        "type_counts": {kind: n for kind, n in type_counts.items() if n},
        "non_null_count": len(present),
        "null_count": len(null_lines),
        "null_rate": round(len(null_lines) / len(cells), 6) if cells else 0.0,
        "distinct_count": len({value for _, value, _ in present}),
        "min": min(bounded) if bounded else None,
        "max": max(bounded) if bounded else None,
    }
    return column, null_lines, drift


def _resolve_type(type_counts: dict[str, int]) -> str:
    counts = dict(type_counts)
    if counts[INT] and counts[FLOAT]:
        counts[FLOAT] += counts[INT]
        counts[INT] = 0
    if not any(counts.values()):
        return STRING
    # max() keeps the first maximal item, so ties follow _TYPE_ORDER.
    return max(_TYPE_ORDER, key=lambda kind: counts[kind])


def _parse(value: str, column_type: str) -> Any:
    if column_type == INT:
        return int(value)
    if column_type == FLOAT:
        return float(value)
    if column_type == BOOL:
        return _BOOL_TOKENS[value.lower()]
    # ISO dates order correctly as strings and stay JSON-serializable.
    return value


def _duplicate_headers(names: list[str], header_line: int) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for position, name in enumerate(names, 1):
        positions.setdefault(name, []).append(position)
    return [
        {"name": name, "line": header_line, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]


def _is_valid_date(value: str) -> bool:
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True
