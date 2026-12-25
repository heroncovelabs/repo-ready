"""Profile CSV text and detect data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The first non-empty record is
the header; empty lines are skipped and never count as rows.

Dialect
-------
When no ``delimiter`` is given it is sniffed from the start of the text among
``,``, ``;``, tab and ``|``, falling back to ``,``.  The quote character is
always ``"``.

Values
------
Cells are stripped of surrounding whitespace.  A cell is null when it is empty
or one of ``NA``, ``N/A``, ``NULL`` or ``None`` (case-insensitive).  Every
other cell is classified, in this order, as ``bool`` (``true``/``false``,
case-insensitive), ``int``, ``float`` (finite decimal or exponent notation),
``iso_date`` (a valid ``YYYY-MM-DD`` calendar date) or ``string``.

Columns
-------
A column whose non-null values are all ``int`` or ``float`` is ``float`` if
any value is a float.  Otherwise the column type is its most common value
kind, ints counting as floats when floats are present; ties are broken in the
order ``int``, ``float``, ``bool``, ``iso_date``, ``string``.  A column with no
non-null values is ``string``.  ``min``/``max`` cover the values conforming to
the column type (any value conforms to ``string``) and are ``None`` when there
are none.  ``null_rate`` is ``null_count / row_count`` rounded to six places
(``0.0`` without rows) and ``distinct_count`` counts distinct non-null cells.

Anomalies
---------
``ragged_rows``
    Rows whose cell count differs from the header.  Missing cells count as
    nulls and extra cells are ignored.
``duplicate_headers``
    Header names that occur more than once, with their 1-based column indices.
``high_null_columns``
    Columns whose ``null_rate`` is at least ``null_threshold``, with the lines
    of their null cells.
``type_drift``
    Non-null cells that do not conform to their column's type.

All line numbers are 1-based physical lines of the input; a record spanning
several lines (quoted newlines) is reported at its first line.  Columns keep
header order and every anomaly list is sorted by line, then column index.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPE_ORDER", "classify_value", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 8192
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value):
    """Return the kind of a stripped cell, or ``None`` when it is null."""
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


def _sniff_delimiter(text):
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], _SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text, delimiter):
    """Yield ``(line, cells)`` for every non-empty record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    next_line = 1
    for cells in reader:
        line = next_line
        next_line = reader.line_num + 1
        if cells:
            yield line, cells


def _column_type(kinds):
    counts = Counter(kinds)
    if not counts:
        return "string"
    if "float" in counts:
        counts["float"] += counts.pop("int", 0)
    return max(TYPE_ORDER, key=lambda kind: (counts[kind], -TYPE_ORDER.index(kind)))


def _conforms(kind, column_type):
    return column_type == "string" or kind == column_type or (kind == "int" and column_type == "float")


def profile_csv(text, *, delimiter=None, null_threshold=0.5):
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    header_line, header = next(records, (None, []))
    header = [name.strip() for name in header]
    width = len(header)

    ragged_rows = []
    # Per column: list of (line, stripped value, kind) for every row.
    cells_by_column = [[] for _ in range(width)]
    row_count = 0
    for line, cells in records:
        row_count += 1
        if len(cells) != width:
            ragged_rows.append({"line": line, "expected": width, "actual": len(cells)})
        for index in range(width):
            value = cells[index].strip() if index < len(cells) else ""
            cells_by_column[index].append((line, value, classify_value(value)))

    positions = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"line": header_line, "name": name, "columns": indices}
        for name, indices in positions.items()
        if len(indices) > 1
    ]
    duplicate_headers.sort(key=lambda item: item["columns"][0])

    columns = []
    high_null_columns = []
    type_drift = []
    for index, (name, cells) in enumerate(zip(header, cells_by_column), start=1):
        column_type = _column_type(kind for _, _, kind in cells if kind is not None)
        null_lines = [line for line, _, kind in cells if kind is None]
        values = []
        for line, value, kind in cells:
            if kind is None:
                continue
            if _conforms(kind, column_type):
                values.append(_convert(value, column_type))
            else:
                type_drift.append(
                    {
                        "line": line,
                        "column": index,
                        "name": name,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )
        null_rate = round(len(null_lines) / row_count, 6) if row_count else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, kind in cells if kind is not None}),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
        )
        if row_count and null_rate >= null_threshold:
            high_null_columns.append(
                {"column": index, "name": name, "null_rate": null_rate, "lines": null_lines}
            )

    type_drift.sort(key=lambda item: (item["line"], item["column"]))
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
