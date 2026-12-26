"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.

Dialect
-------
Unless a delimiter is given, each of ``,``, ``;``, tab and ``|`` is tried on
the header record and the one producing the most fields wins (ties go to the
earlier candidate).  Blank lines are skipped everywhere; the first non-blank
record is the header.

Column schema
-------------
Every cell is stripped and classified as ``null`` (empty or one of
:data:`NULL_TOKENS`, case-insensitive), ``bool`` (``true``/``false``),
``int``, ``float``, ``iso_date`` (``YYYY-MM-DD``) or ``string``.  A column's
type is its most frequent non-null cell type, ties broken by the order of
:data:`TYPES`; ``int`` cells are compatible with a ``float`` column, so a
column mixing only the two is ``float``.  A column without values is
``string``.  ``min``/``max`` cover the compatible cells only and are
numbers, booleans or strings (ISO dates compare as strings).  Missing cells
of short rows count as nulls; extra cells of long rows are ignored.

Anomalies
---------
``duplicate_header``
    A header name used by more than one column, reported once per name.
``ragged_row``
    A record whose field count differs from the header's.
``type_drift``
    A non-null cell whose type is incompatible with its column's type.
``high_null``
    A column whose null rate is at least ``null_threshold``.

Line numbers are 1-based physical lines of the record's first line, so
quoted fields spanning several lines are handled.  Anomalies are listed as
header anomalies, then row anomalies in line and column order, then column
anomalies in column order.  Columns are listed in header order.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
    """Return the type name of a stripped cell, or ``"null"``."""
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


def _compatible(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or (cell_type, column_type) == ("int", "float")


def _convert(value: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _infer_type(counts: Counter) -> str:
    if not counts:
        return "string"
    if set(counts) == {"int", "float"}:
        return "float"
    return max(TYPES, key=lambda name: (counts[name], -TYPES.index(name)))


def _records(text: str, delimiter: str):
    """Yield ``(line, fields)`` for each non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    line = 1
    for fields in reader:
        if fields:
            yield line, fields
        line = reader.line_num + 1


def _sniff_delimiter(text: str) -> str:
    def width(delimiter: str) -> int:
        first = next(_records(text, delimiter), None)
        return len(first[1]) if first else 0

    return max(CANDIDATE_DELIMITERS, key=lambda d: (width(d), -CANDIDATE_DELIMITERS.index(d)))


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    header = next(records, None)
    if header is None:
        return report
    header_line, names = header
    names = [name.strip() for name in names]
    report["header_line"] = header_line
    anomalies = report["anomalies"]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "column": name, "indices": indices}
            )

    # Per column: list of (line, stripped value, cell type) for non-null cells.
    cells: list[list[tuple[int, str, str]]] = [[] for _ in names]
    row_lines: list[int] = []
    for line, fields in records:
        row_lines.append(line)
        if len(fields) != len(names):
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": len(names), "actual": len(fields)}
            )
        for index, raw in enumerate(fields[: len(names)]):
            value = raw.strip()
            cell_type = _classify(value)
            if cell_type != "null":
                cells[index].append((line, value, cell_type))

    row_count = len(row_lines)
    report["row_count"] = row_count
    column_types = [_infer_type(Counter(t for _, _, t in column)) for column in cells]

    # Type drift is reported per row, so collect it and sort by (line, column).
    drift = []
    for index, (column, column_type) in enumerate(zip(cells, column_types)):
        for line, value, cell_type in column:
            if not _compatible(cell_type, column_type):
                drift.append((line, index, value, cell_type))
    for line, index, value, cell_type in sorted(drift):
        anomalies.append(
            {
                "kind": "type_drift",
                "line": line,
                "column": names[index],
                "index": index,
                "expected": column_types[index],
                "actual": cell_type,
                "value": value,
            }
        )
    anomalies.sort(key=lambda a: (a["kind"] != "duplicate_header", a["line"]))

    for index, (name, column, column_type) in enumerate(zip(names, cells, column_types)):
        null_count = row_count - len(column)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        values = [_convert(v, column_type) for _, v, t in column if _compatible(t, column_type)]
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({v for _, v, _ in column}),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
        )
        if row_count and null_rate >= null_threshold:
            anomalies.append(
                {"kind": "high_null", "column": name, "index": index, "null_rate": null_rate}
            )
    return report
