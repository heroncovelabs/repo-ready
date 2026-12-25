"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
first non-blank record is the header; every later non-blank record is a data
row.  Blank lines are skipped.

Dialect
-------
The delimiter is sniffed from a sample of the text among ``,``, ``;``, tab
and ``|``, falling back to ``,`` when the sniffer cannot decide.  An explicit
``delimiter`` argument disables sniffing.

Types
-----
Each stripped cell is classified as ``null`` (empty or one of
:data:`NULL_TOKENS`, case-insensitive), ``bool`` (``true``/``false``),
``int``, ``float``, ``iso_date`` (a valid ``YYYY-MM-DD``) or ``string``.
A column's type is the most common non-null cell type, with ``int`` cells
counting towards ``float`` when the column holds both; ties are broken in the
order of :data:`TYPES`.  A column without non-null cells is ``string``.

``min``/``max`` are taken over cells compatible with the column type: numbers
for ``int``/``float``, booleans for ``bool``, ISO strings for ``iso_date`` and
raw text for ``string``.  ``distinct_count`` counts distinct non-null values.

Issues
------
``duplicate_header``
    A header name (after stripping) appears more than once.
``ragged_row``
    A row has a different number of cells than the header.  Missing cells
    are treated as null and extra cells are ignored.
``type_drift``
    A non-null cell is incompatible with its column type.  Columns of type
    ``string`` accept any value and never drift.
``high_null_column``
    A column's null rate exceeds ``high_null_threshold``.

Every row-level issue carries the exact 1-based physical ``line`` where its
record starts (quoted fields may span lines).  Issues are ordered: duplicate
headers, then row issues by line and column, then high-null columns by
column order.  The report contains only dicts, lists, strings, numbers,
booleans and ``None``, so it is JSON-serializable and fully deterministic.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any, Iterator

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 4096
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
    """Return the type name of a stripped cell value, or ``"null"``."""
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return "null"
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _is_compatible(cell_type: str, column_type: str) -> bool:
    if column_type == "string":
        return True
    return cell_type == column_type or (cell_type, column_type) == ("int", "float")


def _convert(value: str, column_type: str) -> Any:
    """Convert a compatible cell to the comparable value used for bounds."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _infer_type(type_counts: Counter) -> str:
    counts = Counter(type_counts)
    if counts["int"] and counts["float"]:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(TYPES, key=lambda name: (counts[name], -TYPES.index(name)))


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], _SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _records(text: str, delimiter: str) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(start_line, cells)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    previous_line = 0
    for cells in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if cells and any(cell.strip() for cell in cells):
            yield start_line, cells


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report has ``dialect``, ``header_line``, ``row_count``, ``columns``
    (one entry per header column, in column order) and ``issues``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "issues": [],
    }
    first = next(records, None)
    if first is None:
        return report

    header_line, raw_header = first
    header = [name.strip() for name in raw_header]
    width = len(header)
    report["header_line"] = header_line

    header_issues: list[dict[str, Any]] = []
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            header_issues.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "name": name,
                    "columns": indexes,
                }
            )

    # Per column: list of (line, stripped value, cell type).
    cells: list[list[tuple[int, str, str]]] = [[] for _ in header]
    ragged: list[dict[str, Any]] = []
    row_count = 0
    for line, row in records:
        row_count += 1
        if len(row) != width:
            ragged.append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(row)}
            )
        for index in range(width):
            value = row[index].strip() if index < len(row) else ""
            cells[index].append((line, value, _classify(value)))

    columns: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        type_counts = Counter(kind for _, _, kind in cells[index] if kind != "null")
        column_type = _infer_type(type_counts)
        null_lines = [line for line, _, kind in cells[index] if kind == "null"]
        null_rate = round(len(null_lines) / row_count, 4) if row_count else 0.0
        bounds = []
        for line, value, kind in cells[index]:
            if kind == "null":
                continue
            if _is_compatible(kind, column_type):
                bounds.append(_convert(value, column_type))
            else:
                drift.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": index,
                        "name": name,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "type_counts": {kind: type_counts[kind] for kind in TYPES if type_counts[kind]},
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, kind in cells[index] if kind != "null"}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if row_count and null_rate > high_null_threshold:
            high_null.append(
                {
                    "kind": "high_null_column",
                    "column": index,
                    "name": name,
                    "null_rate": null_rate,
                    "lines": null_lines,
                }
            )

    row_issues = sorted(ragged + drift, key=lambda issue: (issue["line"], issue.get("column", -1)))
    report["row_count"] = row_count
    report["columns"] = columns
    report["issues"] = header_issues + row_issues + high_null
    return report
