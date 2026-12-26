"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only and returns a JSON-serializable report.

Dialect
-------
Unless ``delimiter`` is given, it is chosen from ``,``, ``;``, tab and ``|``
as the candidate occurring most often in the first non-blank line (ties go to
the earlier candidate; ``,`` when none occurs).  Fields use ``"`` quoting.

Schema
------
The first non-blank record is the header; blank lines are skipped.  Each cell
is stripped and classified as ``null`` (empty, ``na``, ``n/a``, ``null``,
``none``; case-insensitive), ``bool`` (``true``/``false``), ``int``,
``float`` (finite decimals or exponent notation), ``iso_date``
(``YYYY-MM-DD`` that is a real calendar date) or ``string``.  Cells missing
from short rows count as null; extra cells in long rows are ignored.

A column's type is its most common non-null cell type, where ``int`` cells
count towards ``float`` when the column also holds floats.  Ties go to the
earlier type in :data:`TYPES`; columns with no non-null cells are
``string``.  ``min``/``max`` are computed over the cells matching the column
type (numbers for ``int``/``float``, booleans for ``bool``, ISO strings for
``iso_date``, lexicographic for ``string``) and are ``None`` when there are
none.  ``distinct_count`` counts distinct stripped non-null values and
``null_rate`` is the fraction of data rows that are null, rounded to six
decimals.

Anomalies
---------
``duplicate_header``
    A header name (after stripping) appears more than once; reported once
    per repeated name at the header line with every 1-based ``positions``.
``ragged_row``
    A data row's field count differs from the header's.
``type_drift``
    A non-null cell whose type does not fit the column type.
``high_null``
    A column with at least one null cell whose ``null_rate`` is at least
    ``high_null_threshold``.  ``line`` is the first null cell's line and
    ``null_lines`` lists every one.

Every anomaly has ``kind``, 1-based ``line``, ``column`` (name or ``None``)
and ``message``.  Line numbers are physical lines of the input, so a record
spanning several lines is reported at the line where it starts.  Columns are
listed in header order and anomalies are sorted by line, column position and
kind, so equal inputs always give equal reports.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["DELIMITER_CANDIDATES", "NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
DELIMITER_CANDIDATES = (",", ";", "\t", "|")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_KIND_ORDER = {"duplicate_header": 0, "ragged_row": 1, "type_drift": 2, "high_null": 3}


def classify_value(value: str) -> str | None:
    """Return the type name of a raw cell, or ``None`` for a null cell."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if text.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text) and math.isfinite(float(text)):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    best = max(DELIMITER_CANDIDATES, key=first_line.count)
    return best if first_line.count(best) else ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    while True:
        start_line = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            return records
        if fields:
            records.append((start_line, fields))


def _column_type(type_counts: Counter) -> str:
    counts = dict(type_counts)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(TYPES, key=lambda name: counts.get(name, 0))


def _fits(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or (cell_type == "int" and column_type == "float")


def _convert(text: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _profile_column(index, name, cells, row_count, threshold):
    """Profile one column given its ``(line, stripped_text, type)`` cells."""
    null_lines = [line for line, _, cell_type in cells if cell_type is None]
    present = [(line, text, cell_type) for line, text, cell_type in cells if cell_type is not None]
    column_type = _column_type(Counter(cell_type for _, _, cell_type in present))
    values = [_convert(text, column_type) for _, text, cell_type in present if _fits(cell_type, column_type)]
    null_rate = round(len(null_lines) / row_count, 6) if row_count else 0.0

    anomalies = [
        {
            "kind": "type_drift",
            "line": line,
            "column": name,
            "message": f"value {text!r} is {cell_type}, expected {column_type}",
            "expected": column_type,
            "actual": cell_type,
            "value": text,
        }
        for line, text, cell_type in present
        if not _fits(cell_type, column_type)
    ]
    if null_lines and null_rate >= threshold:
        anomalies.append(
            {
                "kind": "high_null",
                "line": null_lines[0],
                "column": name,
                "message": f"null rate {null_rate} is at least {threshold}",
                "null_rate": null_rate,
                "null_lines": null_lines,
            }
        )
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({text for _, text, _ in present}),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }
    return profile, anomalies


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The report has ``dialect``, ``header_line`` (``None`` for empty input),
    ``row_count``, ``columns`` in header order and sorted ``anomalies``.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    (header_line, header), rows = records[0], records[1:]
    names = [name.strip() for name in header]
    anomalies = []
    for name, count in Counter(names).items():
        if count > 1:
            positions = [i + 1 for i, other in enumerate(names) if other == name]
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "message": f"header {name!r} appears {count} times",
                    "positions": positions,
                }
            )
    for line, fields in rows:
        if len(fields) != len(names):
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "message": f"expected {len(names)} fields, found {len(fields)}",
                    "expected": len(names),
                    "actual": len(fields),
                }
            )

    columns = []
    for index, name in enumerate(names):
        cells = []
        for line, fields in rows:
            raw = fields[index] if index < len(fields) else ""
            cells.append((line, raw.strip(), classify_value(raw)))
        profile, column_anomalies = _profile_column(index + 1, name, cells, len(rows), high_null_threshold)
        columns.append(profile)
        anomalies.extend(column_anomalies)

    positions = {}
    for position, name in enumerate(names, start=1):
        positions.setdefault(name, position)
    anomalies.sort(
        key=lambda a: (a["line"], positions.get(a["column"], 0), _KIND_ORDER[a["kind"]])
    )
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
