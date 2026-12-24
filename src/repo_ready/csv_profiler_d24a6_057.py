"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The first non-blank record is the header; every later
non-blank record is a data row.  Blank lines are skipped.

Dialect
-------
When no ``delimiter`` is given it is sniffed with :class:`csv.Sniffer`
among ``,``, ``;``, tab and ``|``, falling back to ``,``.

Values
------
Cells are stripped of surrounding whitespace.  A cell is *null* when it is
empty or one of ``na``, ``n/a``, ``null`` or ``none`` (case-insensitive).
Every other cell is classified, in this order, as:

``bool``      ``true`` or ``false`` (case-insensitive)
``int``       optional sign followed by digits
``float``     decimal and/or exponent notation (no ``nan``/``inf``)
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

Column types
------------
A column's type is the most common class among its non-null cells, where
``int`` cells count as ``float`` once the column holds any ``float`` cell.
Ties between classes, and columns without non-null cells, are ``string``.
Cells whose class does not fit the column type are *type drift*; ``int``
fits ``float`` and anything fits ``string``.  ``min``/``max`` are computed
over fitting cells only: numerically for numbers, as booleans for ``bool``
and lexicographically for dates (ISO order is chronological) and strings.

Anomalies
---------
``ragged_rows``        rows whose field count differs from the header's;
                       missing cells count as null, extra cells are ignored
``duplicate_headers``  header names that occur more than once
``high_null_columns``  columns whose null rate is at least ``null_threshold``
``type_drift``         cells that do not fit their column type

Line numbers are 1-based physical lines of the input where the record
starts, so quoted fields spanning several lines are reported at their first
line.  The report is a plain dict of JSON-serializable values; columns keep
header order and anomalies are sorted by line, then column position.
"""

import csv
import io
import re
from datetime import date

__all__ = ["NULL_TOKENS", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_SNIFF_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value):
    """Return the class of a non-null stripped cell."""
    if value.lower() in ("true", "false"):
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


def _column_type(classes):
    """Pick the column type from the classes of its non-null cells."""
    counts = {}
    has_float = "float" in classes
    for kind in classes:
        if kind == "int" and has_float:
            kind = "float"
        counts[kind] = counts.get(kind, 0) + 1
    if not counts:
        return "string"
    best = max(counts.values())
    winners = [kind for kind, count in counts.items() if count == best]
    return winners[0] if len(winners) == 1 else "string"


def _fits(kind, column_type):
    return kind == column_type or column_type == "string" or (kind == "int" and column_type == "float")


def _bound_key(value, column_type):
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _sniff_delimiter(text):
    try:
        return csv.Sniffer().sniff(text, delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text, delimiter):
    """Yield ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row and any(cell.strip() for cell in row):
            yield start_line, row


def profile_csv(text, *, delimiter=None, null_threshold=0.5):
    """Profile CSV ``text`` and return a JSON-serializable report dict."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    header_line, header = next(records, (None, []))
    header = [name.strip() for name in header]
    width = len(header)

    cells = [[] for _ in header]  # per column: (line, stripped value) pairs
    ragged_rows = []
    row_count = 0
    for line, row in records:
        row_count += 1
        if len(row) != width:
            ragged_rows.append({"line": line, "expected": width, "actual": len(row)})
        for index in range(width):
            value = row[index].strip() if index < len(row) else ""
            cells[index].append((line, value))

    positions = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index + 1)
    duplicate_headers = [
        {"name": name, "line": header_line, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]

    columns = []
    high_null_columns = []
    type_drift = []
    for index, name in enumerate(header):
        present = [(line, value, _classify(value)) for line, value in cells[index] if value.lower() not in NULL_TOKENS]
        column_type = _column_type([kind for _, _, kind in present])
        null_count = row_count - len(present)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        fitting = []
        for line, value, kind in present:
            if _fits(kind, column_type):
                fitting.append(_bound_key(value, column_type))
            else:
                type_drift.append(
                    {
                        "line": line,
                        "column": name,
                        "position": index + 1,
                        "value": value,
                        "expected": column_type,
                        "actual": kind,
                    }
                )
        columns.append(
            {
                "position": index + 1,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(fitting) if fitting else None,
                "max": max(fitting) if fitting else None,
            }
        )
        if row_count and null_rate >= null_threshold:
            high_null_columns.append({"column": name, "position": index + 1, "null_rate": null_rate})

    type_drift.sort(key=lambda issue: (issue["line"], issue["position"]))
    return {
        "dialect": {"delimiter": delimiter},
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
