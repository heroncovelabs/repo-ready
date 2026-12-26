"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped.

Dialect
-------
Unless ``delimiter`` is given, it is chosen from ``,``, ``;``, tab and ``|``
as the candidate that splits the header into the most fields (ties go to the
earlier candidate, so plain single-column text uses ``,``).

Types
-----
Each cell is stripped of surrounding whitespace.  Empty cells, cells missing
from short rows and the case-insensitive tokens in :data:`NULL_TOKENS` are
null.  Other cells are classified, in this order, as

``bool``      ``true`` or ``false`` (case-insensitive)
``int``       optional sign followed by digits
``float``     decimal or exponent notation (``nan`` and ``inf`` excluded)
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

A column's type is the most common non-null cell type (ties go to the
earlier type in :data:`TYPES`).  A column holding only ints and floats is a
``float`` column, and ints are always compatible with a ``float`` column.  A
column without non-null cells is a ``string`` column.  ``min`` and ``max``
cover the cells compatible with the column type (numbers for ``int`` and
``float``, booleans for ``bool``, ISO strings for ``iso_date`` and
lexicographic strings for ``string``) and are ``None`` when there are none.

Anomalies
---------
``ragged_rows``        data rows whose field count differs from the header
``duplicate_headers``  header names (after stripping) used more than once
``high_null_columns``  columns whose null rate is at least ``high_null_threshold``
``type_drift``         non-null cells incompatible with their column type

Line numbers are 1-based physical lines where the record starts, so a quoted
field spanning several lines reports its first line.  The report is a plain
dict of JSON-serializable values; columns appear in header order and every
anomaly list is sorted by line, then column index.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

DELIMITERS = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"null", "none", "na", "n/a"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(cell):
    return cell == "" or cell.lower() in NULL_TOKENS


def _classify(cell):
    """Return the type name of a non-null, stripped cell."""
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


def _convert(cell, column_type):
    if column_type == "int":
        return int(cell)
    if column_type == "float":
        return float(cell)
    if column_type == "bool":
        return cell.lower() == "true"
    return cell


def _compatible(cell_type, column_type):
    return cell_type == column_type or (cell_type, column_type) == ("int", "float")


def _column_type(type_counts):
    if not type_counts:
        return "string"
    if set(type_counts) == {"int", "float"}:
        return "float"
    return max(TYPES, key=lambda name: (type_counts.get(name, 0), -TYPES.index(name)))


def _detect_delimiter(text):
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    return max(DELIMITERS, key=lambda d: (len(next(csv.reader([first_line], delimiter=d), [])), -DELIMITERS.index(d)))


def _read_records(text, delimiter):
    """Yield ``(line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    next_line = 1
    for fields in reader:
        line = next_line
        next_line = reader.line_num + 1
        if any(field.strip() for field in fields):
            yield line, fields


def profile_csv(text, *, delimiter=None, high_null_threshold=0.5):
    """Return a deterministic, JSON-serializable profile of CSV ``text``."""
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = list(_read_records(text, delimiter))
    report = {
        "dialect": {"delimiter": delimiter},
        "header": [],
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

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["header"] = header
    report["row_count"] = len(rows)

    positions = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies["duplicate_headers"].append({"name": name, "line": header_line, "columns": indexes})

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies["ragged_rows"].append({"line": line, "expected": len(header), "actual": len(fields)})

    for index, name in enumerate(header):
        cells = []
        null_count = 0
        for line, fields in rows:
            cell = fields[index].strip() if index < len(fields) else ""
            if _is_null(cell):
                null_count += 1
            else:
                cells.append((line, cell, _classify(cell)))
        type_counts = Counter(cell_type for _, _, cell_type in cells)
        column_type = _column_type(type_counts)
        values = []
        for line, cell, cell_type in cells:
            if _compatible(cell_type, column_type):
                values.append(_convert(cell, column_type))
            else:
                anomalies["type_drift"].append(
                    {"line": line, "column": index, "name": name, "value": cell, "expected": column_type, "actual": cell_type}
                )
        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        if rows and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append({"column": index, "name": name, "null_rate": null_rate})
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({cell for _, cell, _ in cells}),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
                "type_counts": {t: type_counts[t] for t in TYPES if type_counts[t]},
            }
        )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["column"]))
    return report
