"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still counted, so every
reported line number is the 1-based physical line on which a record starts
(a quoted field may span several lines).

Values
------
A value is stripped of surrounding whitespace before it is classified.  It is
null when it is empty or one of ``null``, ``none``, ``na`` or ``n/a``
(case-insensitive).  Otherwise it is the first matching type of:

``int``
    Optional sign followed by digits, e.g. ``-42``.
``float``
    Decimal or exponent notation, e.g. ``3.5``, ``.5`` or ``1e3``.
``bool``
    ``true`` or ``false`` (case-insensitive).
``iso_date``
    A valid calendar date written ``YYYY-MM-DD``.
``string``
    Anything else.

Column types
------------
A column's type is the most common type among its non-null values, where
``int`` values count towards ``float`` if the column holds any float.  Ties
are broken in the order ``int``, ``float``, ``bool``, ``iso_date``,
``string``.  A column without non-null values is ``string``.  Values that do
not conform to the column type are type drift; every value conforms to a
``string`` column and ``int`` values conform to a ``float`` column.

``min`` and ``max`` are computed over conforming values: numbers for numeric
columns, ``false``/``true`` for bool, ISO strings for dates and
lexicographic order for strings.  ``distinct_count`` counts distinct
stripped non-null values.

Anomalies
---------
``ragged_row``
    A data row whose cell count differs from the header.  Missing cells are
    profiled as nulls; extra cells are ignored.
``duplicate_header``
    A header name (compared after stripping) already used by an earlier
    column.  Reported at the header line.
``high_null``
    A column whose null rate is at least ``high_null_threshold``.  Reported
    at the header line, with the lines holding the nulls.
``type_drift``
    A non-null value that does not conform to its column type.

Anomalies are sorted by line, column and kind; columns keep header order.
The report contains only dicts, lists, strings, numbers, booleans and
``None``, so it serialises to JSON unchanged.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPE_ORDER", "classify_value", "profile_csv"]

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})

_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(raw):
    """Return the type name of ``raw``, or ``None`` if it is null."""
    value = raw.strip()
    if value.lower() in NULL_TOKENS:
        return None
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _parse(value, type_name):
    """Convert a stripped ``value`` to an orderable, JSON-safe bound."""
    if type_name == "int":
        return int(value)
    if type_name == "float":
        return float(value)
    if type_name == "bool":
        return value.lower() == "true"
    return value


def _conforms(value_type, column_type):
    return value_type == column_type or column_type == "string" or (
        value_type == "int" and column_type == "float"
    )


def _column_type(type_counts):
    counts = dict(type_counts)
    if counts.get("float") and counts.get("int"):
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(TYPE_ORDER, key=lambda name: (counts.get(name, 0), -TYPE_ORDER.index(name)))


def _detect_delimiter(text):
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], delimiters=_CANDIDATE_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text, delimiter):
    """Yield ``(start_line, cells)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    previous_end = 0
    for cells in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if cells:
            yield start_line, cells


def profile_csv(text, *, delimiter=None, high_null_threshold=0.5):
    """Profile CSV ``text`` and return a JSON-serialisable report.

    ``delimiter`` defaults to the one sniffed from ``,``, ``;``, tab and
    ``|`` (falling back to ``,``).  ``high_null_threshold`` is the null rate,
    between 0 and 1, from which a column is reported as ``high_null``.
    """
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _detect_delimiter(text)

    records = list(_read_records(text, delimiter))
    report = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    anomalies = []

    first_index = {}
    for index, name in enumerate(header):
        key = name.strip()
        if key in first_index:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": index,
                    "name": key,
                    "first_column": first_index[key],
                }
            )
        else:
            first_index[key] = index

    for line, cells in rows:
        if len(cells) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "expected": width,
                    "actual": len(cells),
                }
            )

    columns = []
    for index, name in enumerate(header):
        cells = [(line, row[index].strip() if index < len(row) else "") for line, row in rows]
        typed = [(line, value, classify_value(value)) for line, value in cells]
        null_lines = [line for line, _, value_type in typed if value_type is None]
        non_null = [entry for entry in typed if entry[2] is not None]
        column_type = _column_type(Counter(value_type for _, _, value_type in non_null))

        bounds = []
        for line, value, value_type in non_null:
            if _conforms(value_type, column_type):
                bounds.append(_parse(value, column_type))
            else:
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": index,
                        "name": name.strip(),
                        "expected": column_type,
                        "actual": value_type,
                        "value": value,
                    }
                )

        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        if rows and null_rate >= high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "line": header_line,
                    "column": index,
                    "name": name.strip(),
                    "null_rate": null_rate,
                    "null_lines": null_lines,
                }
            )

        columns.append(
            {
                "index": index,
                "name": name.strip(),
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in non_null}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )

    anomalies.sort(
        key=lambda item: (
            item["line"],
            -1 if item["column"] is None else item["column"],
            item["kind"],
        )
    )
    report.update(
        header_line=header_line,
        row_count=len(rows),
        column_count=width,
        columns=columns,
        anomalies=anomalies,
    )
    return report
