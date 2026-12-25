"""Profile CSV text and detect data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard library :mod:`csv`
module, treats the first non-blank record as the header and returns a
JSON-serializable report.  Blank lines are skipped.

Dialect
-------
The delimiter is sniffed from ``,``, ``;``, tab and ``|`` (falling back to
``,``) unless one is passed explicitly.  The report records the delimiter
and quote character that were used.

Columns
-------
Each cell is stripped of surrounding whitespace.  Cells matching a null token
(``""``, ``na``, ``n/a``, ``null``, ``none``; case-insensitive) are nulls, and
cells missing from short rows count as nulls too.  Every other cell is
classified as one of ``int``, ``float``, ``bool`` (``true``/``false``),
``iso_date`` (``YYYY-MM-DD``) or ``string``.

A column's type is its most common cell type, where ``int`` cells widen to
``float`` when both appear; ties are broken by the order of
:data:`TYPES`.  A column with no values is typed ``string``.  ``min`` and
``max`` are computed over the cells that match the column type (numbers for
``int``/``float``, booleans for ``bool``, ISO strings for ``iso_date``,
lexicographic for ``string``).  ``distinct_count`` counts distinct non-null
cells.  Columns are listed in header order.

Anomalies
---------
``ragged_row``
    A record whose field count differs from the header's.
``duplicate_header``
    A header name used by more than one column (reported once per name).
``high_null``
    A column whose null rate is at least ``null_threshold``.
``type_drift``
    A non-null cell whose type does not match its column's type.

Every anomaly carries the 1-based physical ``line`` where its record starts
(the header line for ``duplicate_header`` and ``high_null``).  Anomalies are
sorted by line, then column index, then kind.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["DEFAULT_NULL_THRESHOLD", "NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
DEFAULT_NULL_THRESHOLD = 0.5

_SNIFF_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_KIND_ORDER = {"ragged_row": 0, "duplicate_header": 1, "high_null": 2, "type_drift": 3}


def classify_value(value):
    """Return the type of a stripped cell, or ``None`` if it is a null."""
    if value.lower() in NULL_TOKENS:
        return None
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value, kind):
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return value.lower() == "true"
    return value


def _matches(cell_type, column_type):
    return cell_type == column_type or (cell_type == "int" and column_type == "float")


def _column_type(cell_types):
    counts = Counter(cell_types)
    if not counts:
        return "string"
    if counts["int"] and counts["float"]:
        counts["float"] += counts.pop("int")
    return max(TYPES, key=lambda kind: (counts[kind], -TYPES.index(kind)))


def _sniff_delimiter(text):
    try:
        return csv.Sniffer().sniff(text[:65536], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text, delimiter):
    """Yield ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    previous_end = 0
    for fields in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if fields:
            yield start, fields


def profile_csv(text, *, delimiter=None, null_threshold=DEFAULT_NULL_THRESHOLD):
    """Profile CSV ``text`` and return a deterministic report dict."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = list(_read_records(text, delimiter))
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    anomalies = []

    positions = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "column": indexes[0],
                 "name": name, "columns": indexes}
            )

    cells = [[] for _ in range(width)]
    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(
                {"kind": "ragged_row", "line": line, "column": None,
                 "expected": width, "actual": len(fields)}
            )
        for index in range(width):
            value = fields[index].strip() if index < len(fields) else ""
            cells[index].append((line, value, classify_value(value)))

    columns = []
    for index, name in enumerate(header):
        column_cells = cells[index]
        values = [(line, value, kind) for line, value, kind in column_cells if kind is not None]
        column_type = _column_type(kind for _, _, kind in values)
        conforming = [_convert(value, column_type) for _, value, kind in values
                      if _matches(kind, column_type)]
        null_count = len(column_cells) - len(values)
        null_rate = round(null_count / len(column_cells), 6) if column_cells else 0.0
        columns.append({
            "index": index,
            "name": name,
            "type": column_type,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len({value for _, value, _ in values}),
            "min": min(conforming) if conforming else None,
            "max": max(conforming) if conforming else None,
        })
        if column_cells and null_rate >= null_threshold:
            anomalies.append(
                {"kind": "high_null", "line": header_line, "column": index,
                 "name": name, "null_rate": null_rate}
            )
        for line, value, kind in values:
            if not _matches(kind, column_type):
                anomalies.append(
                    {"kind": "type_drift", "line": line, "column": index, "name": name,
                     "expected": column_type, "actual": kind, "value": value}
                )

    anomalies.sort(key=lambda a: (
        a["line"], -1 if a["column"] is None else a["column"], _KIND_ORDER[a["kind"]]))
    report.update(header_line=header_line, row_count=len(rows), columns=columns,
                  anomalies=anomalies)
    return report
