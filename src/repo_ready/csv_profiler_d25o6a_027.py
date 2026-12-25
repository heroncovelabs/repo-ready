"""Profile the dialect and schema of CSV text and flag data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still count towards line
numbers, and a quoted field spanning several physical lines is reported at the
line where its record starts.  All line numbers are 1-based.

Dialect
-------
The delimiter is sniffed from the first lines among ``,``, ``;``, tab and
``|`` and falls back to ``,`` when sniffing fails.  It can also be given
explicitly.  The quote character is always ``"`` and a leading byte order
mark is ignored.

Column profile
--------------
Cells are stripped of surrounding whitespace.  A cell is null when it is empty
or one of ``NA``, ``N/A``, ``null`` or ``none`` (case-insensitive).  Every
non-null cell is classified as ``bool`` (``true``/``false``), ``int``,
``float``, ``iso_date`` (``YYYY-MM-DD``, a valid calendar date) or
``string``.  A column's type is its most common cell type, with ties broken in
the order ``string``, ``iso_date``, ``float``, ``int``, ``bool``; a column
that holds only ints and floats is ``float``.  A column without non-null cells is
``string``.  ``min``/``max`` are computed over the cells that match the column
type (numbers numerically, everything else by its text), ``distinct_count``
counts distinct non-null cells and ``null_rate`` is rounded to 6 places.

Anomalies
---------
``ragged_rows``
    Data rows whose field count differs from the header.  Missing cells are
    treated as null and extra cells are ignored.
``duplicate_headers``
    Header names used by more than one column, with their 1-based positions.
``high_null_columns``
    Columns whose null rate is at least ``null_threshold``.
``type_drift``
    Non-null cells whose type does not match their column type.

The report is a plain dict of JSON-serializable values.  Columns keep their
header order and anomaly lists are sorted by line and column, so equal input
always yields an identical report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["DEFAULT_NULL_THRESHOLD", "NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("bool", "int", "float", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
DEFAULT_NULL_THRESHOLD = 0.5

_BOM = chr(0xFEFF)
_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_LINES = 20
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
# Tie-break priority for the dominant type: lower wins.
_TIE_PRIORITY = {name: rank for rank, name in enumerate(reversed(TYPES))}


def _is_null(cell: str) -> bool:
    return cell.lower() in NULL_TOKENS


def _cell_type(cell: str) -> str:
    """Classify a stripped, non-null cell."""
    if cell.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(cell):
        return "int"
    if _FLOAT_RE.fullmatch(cell):
        return "float"
    if _DATE_RE.fullmatch(cell):
        try:
            date.fromisoformat(cell)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _matches(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or (cell_type, column_type) == ("int", "float")


def _column_type(type_counts: Counter) -> str:
    if not type_counts:
        return "string"
    if set(type_counts) == {"int", "float"}:
        return "float"
    return min(type_counts, key=lambda name: (-type_counts[name], _TIE_PRIORITY[name]))


def _bound_value(cell: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(cell)
    if column_type == "float":
        return float(cell)
    if column_type == "bool":
        return cell.lower() == "true"
    return cell


def _sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:_SNIFF_LINES])
    try:
        return csv.Sniffer().sniff(sample, delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    lines_read = 0
    for fields in reader:
        start_line = lines_read + 1
        lines_read = reader.line_num
        if fields and not (len(fields) == 1 and not fields[0].strip()):
            records.append((start_line, [field.strip() for field in fields]))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report."""
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)

    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    anomalies["duplicate_headers"] = [
        {"name": name, "columns": cols} for name, cols in positions.items() if len(cols) > 1
    ]

    cell_types: list[list[tuple[int, str, str]]] = [[] for _ in header]
    null_counts = [0] * len(header)
    for line, fields in rows:
        if len(fields) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected_fields": len(header), "actual_fields": len(fields)}
            )
        for index in range(len(header)):
            cell = fields[index] if index < len(fields) else ""
            if _is_null(cell):
                null_counts[index] += 1
            else:
                cell_types[index].append((line, cell, _cell_type(cell)))

    for index, name in enumerate(header):
        cells = cell_types[index]
        column_type = _column_type(Counter(kind for _, _, kind in cells))
        bounds = [_bound_value(cell, column_type) for _, cell, kind in cells if _matches(kind, column_type)]
        null_rate = round(null_counts[index] / len(rows), 6) if rows else 0.0
        report["columns"].append(
            {
                "index": index + 1,
                "name": name,
                "type": column_type,
                "null_count": null_counts[index],
                "null_rate": null_rate,
                "distinct_count": len({cell for _, cell, _ in cells}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if rows and null_rate >= null_threshold:
            anomalies["high_null_columns"].append({"column": index + 1, "name": name, "null_rate": null_rate})
        for line, cell, kind in cells:
            if not _matches(kind, column_type):
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "column": index + 1,
                        "name": name,
                        "value": cell,
                        "expected": column_type,
                        "actual": kind,
                    }
                )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["column"]))
    return report
