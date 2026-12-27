"""Profile CSV text: column types, null rates, bounds and data-quality findings.

Only the Python standard library is used.  Output is deterministic: columns
are reported in header order and findings are sorted by line and column.

Column typing
    Every non-null cell (whitespace is stripped) is classified as ``bool``
    (``true``/``false``, any case), ``int``, ``float`` (finite decimal),
    ``iso_date`` (``YYYY-MM-DD`` that names a real date) or ``string``.
    The column type is the most common cell type.  Once a column holds a
    float, its int cells count as float.  Ties go to the more general type
    (``string`` before ``iso_date``, ``bool``, ``float``, ``int``).  Every
    non-null cell whose type differs from the column type is type drift.
    A column without non-null cells is typed ``string``.

Line numbers
    All line numbers are 1-based physical lines of the input.  A record that
    spans several lines (quoted newlines) is reported at its first line.
    Blank lines are skipped.  The first non-blank record is the header.

Findings
    * ``ragged_rows``: data rows whose field count differs from the header.
      Missing trailing cells count as empty; extra cells are ignored.
    * ``duplicate_headers``: header names used by more than one column.
    * ``high_null_columns``: columns with at least one empty cell whose null
      rate is at least ``high_null_threshold``.  Lists the header line and
      the line of every empty cell.
    * ``type_drift``: cells whose type differs from the column type.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["TYPE_NAMES", "profile_csv"]

TYPE_NAMES = ("int", "float", "bool", "iso_date", "string")

# Tie-break order when two types are equally common: earlier wins.
_TIE_ORDER = ("string", "iso_date", "bool", "float", "int")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _classify(value: str) -> tuple[str, Any]:
    """Return ``(type_name, typed_value)`` for a stripped, non-empty cell."""
    if value.lower() in ("true", "false"):
        return "bool", value.lower() == "true"
    if _INT_RE.fullmatch(value):
        try:
            return "int", int(value)
        except ValueError:  # beyond Python's int digit limit
            return "string", value
    if _FLOAT_RE.fullmatch(value):
        number = float(value)
        if math.isfinite(number):
            return "float", number
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            pass
        else:
            return "iso_date", value
    return "string", value


def _records(text: str, delimiter: str):
    """Yield ``(line, fields)`` for each non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            raise ValueError(f"malformed CSV at line {start}: {exc}") from exc
        if fields:
            yield start, fields


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[int]]:
    """Profile one column.

    ``cells`` holds ``(line, stripped_value)`` for every data row, with
    missing cells of short rows given as ``""``.  Returns the column summary,
    its type-drift findings and the lines of its empty cells.
    """
    row_count = len(cells)
    empty_lines = [line for line, value in cells if value == ""]
    classified = [
        (line, value, *_classify(value)) for line, value in cells if value != ""
    ]

    counts = Counter(type_name for _, _, type_name, _ in classified)
    if counts.get("float"):
        counts["float"] += counts.pop("int", 0)
    if classified:
        column_type = max(counts, key=lambda t: (counts[t], -_TIE_ORDER.index(t)))
    else:
        column_type = "string"

    typed: list[Any] = []
    drift: list[dict[str, Any]] = []
    for line, value, type_name, typed_value in classified:
        if type_name == column_type:
            typed.append(typed_value)
        elif column_type == "float" and type_name == "int":
            try:
                typed.append(float(typed_value))
            except OverflowError:
                drift.append(_drift(line, index, name, value, column_type, type_name))
        else:
            drift.append(_drift(line, index, name, value, column_type, type_name))

    null_count = len(empty_lines)
    summary = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_count / row_count if row_count else 0.0,
        "distinct_count": len({value for _, value, _, _ in classified}),
        "min": min(typed) if typed else None,
        "max": max(typed) if typed else None,
        "drift_count": len(drift),
    }
    return summary, drift, empty_lines


def _drift(
    line: int, index: int, name: str, value: str, expected: str, found: str
) -> dict[str, Any]:
    return {
        "line": line,
        "index": index,
        "column": name,
        "value": value,
        "expected_type": expected,
        "found_type": found,
    }


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    Raises ``TypeError`` for non-str input and ``ValueError`` for an invalid
    delimiter, an out-of-range threshold or malformed CSV.
    """
    if not isinstance(text, str):
        raise TypeError("text must be str")
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")

    records = list(_records(text, delimiter))
    if not records:
        header_line: int | None = None
        header: list[str] = []
        body: list[tuple[int, list[str]]] = []
    else:
        header_line, header = records[0]
        body = records[1:]

    width = len(header)
    columns_cells: list[list[tuple[int, str]]] = [[] for _ in range(width)]
    ragged_rows: list[dict[str, int]] = []
    for line, fields in body:
        if len(fields) != width:
            ragged_rows.append({"line": line, "expected": width, "actual": len(fields)})
        for idx in range(width):
            raw = fields[idx] if idx < len(fields) else ""
            columns_cells[idx].append((line, raw.strip()))

    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    high_null_columns: list[dict[str, Any]] = []
    for idx, name in enumerate(header):
        summary, drift, empty_lines = _profile_column(idx, name, columns_cells[idx])
        columns.append(summary)
        type_drift.extend(drift)
        if empty_lines and summary["null_rate"] >= high_null_threshold:
            high_null_columns.append(
                {
                    "index": idx,
                    "column": name,
                    "null_rate": summary["null_rate"],
                    "header_line": header_line,
                    "empty_cell_lines": empty_lines,
                }
            )

    positions: dict[str, list[int]] = {}
    for idx, name in enumerate(header):
        positions.setdefault(name, []).append(idx)
    duplicate_headers = [
        {"name": name, "indices": idxs, "header_line": header_line}
        for name, idxs in positions.items()
        if len(idxs) > 1
    ]

    type_drift.sort(key=lambda d: (d["line"], d["index"]))

    return {
        "delimiter": delimiter,
        "header_line": header_line,
        "header": header,
        "row_count": len(body),
        "column_count": width,
        "columns": columns,
        "findings": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null_columns,
            "type_drift": type_drift,
        },
    }
