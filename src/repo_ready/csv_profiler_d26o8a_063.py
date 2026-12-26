"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard :mod:`csv` module.  The
first non-blank record is the header; every later non-blank record is a data
row.  Blank lines are skipped but still count towards line numbers.

Dialect
-------
The delimiter is sniffed from ``,``, ``;``, tab and ``|`` with
:class:`csv.Sniffer` and falls back to ``,`` when sniffing fails.  An explicit
``delimiter`` argument skips sniffing.

Schema
------
Cells are stripped of surrounding whitespace.  Empty cells and the markers
``na``, ``n/a``, ``null`` and ``none`` (case-insensitive) are nulls.  Each
non-null value is classified as one of:

``int``       optional sign followed by digits, e.g. ``-12``
``float``     decimal or exponent notation, e.g. ``3.5``, ``.5``, ``1e3``
``bool``      ``true`` or ``false`` (case-insensitive)
``iso_date``  a valid ``YYYY-MM-DD`` calendar date
``string``    anything else

A column takes the type shared by all its non-null values, where ``int``
values widen to ``float`` when both appear.  Otherwise the column takes its
most frequent value type (ints counted as floats when floats are present),
with ties going to ``string``.  A column with no non-null values is
``string``.

For each column the report gives the null count and rate, the number of
distinct non-null values, and ``min``/``max`` over the values matching the
column type: numbers for ``int``/``float``, booleans for ``bool`` and strings
for ``iso_date`` and ``string``.  Short rows contribute nulls for their missing
cells; extra cells in long rows are ignored.

Anomalies
---------
``duplicate_header``  a header name repeats an earlier one (reported on the
                      later occurrence)
``ragged_row``        a row has a different number of fields than the header
``type_drift``        a non-null value does not fit the column type; a
                      ``string`` column accepts every value
``high_null``         a column's null rate is at least ``null_threshold``;
                      this is column-wide, so ``line`` is ``None``

Line numbers are 1-based physical lines where the record starts, so quoted
fields spanning several lines are reported at their first line.  Columns are
1-based positions.  Anomalies are sorted by line (column-wide ones last),
column and kind.

The report contains only dicts, lists, strings, numbers, booleans and
``None``, so it is JSON-serializable, and it is fully deterministic.
"""

import csv
import io
import re
from datetime import date

__all__ = ["NULL_MARKERS", "classify_value", "profile_csv"]

NULL_MARKERS = frozenset({"", "na", "n/a", "null", "none"})

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 8192


def classify_value(value):
    """Return the type of a stripped cell, or ``None`` if it is a null."""
    if value.lower() in NULL_MARKERS:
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


def _sniff_delimiter(text):
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text, delimiter):
    """Yield ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if not fields or (len(fields) == 1 and not fields[0].strip()):
            continue
        yield start_line, [field.strip() for field in fields]


def _infer_column_type(type_counts):
    if not type_counts:
        return "string"
    counts = dict(type_counts)
    if "int" in counts and "float" in counts:
        counts["float"] += counts.pop("int")
    if len(counts) == 1:
        return next(iter(counts))
    best = max(counts.values())
    leaders = sorted(name for name, count in counts.items() if count == best)
    return "string" if "string" in leaders or len(leaders) > 1 else leaders[0]


def _fits(value_type, column_type):
    if column_type == "string":
        return True
    if column_type == "float":
        return value_type in ("int", "float")
    return value_type == column_type


def _typed_value(value, column_type):
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _profile_column(index, name, cells, row_count):
    """Profile one column; ``cells`` holds ``(line, value, value_type)``."""
    type_counts = {}
    distinct = set()
    null_count = 0
    for _line, value, value_type in cells:
        if value_type is None:
            null_count += 1
            continue
        type_counts[value_type] = type_counts.get(value_type, 0) + 1
        distinct.add(value)
    column_type = _infer_column_type(type_counts)

    bounds = []
    drift = []
    for line, value, value_type in cells:
        if value_type is None:
            continue
        if _fits(value_type, column_type):
            bounds.append(_typed_value(value, column_type))
        else:
            drift.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": index,
                    "message": (
                        f"column {name!r}: value {value!r} is {value_type}, "
                        f"expected {column_type}"
                    ),
                }
            )

    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len(distinct),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    return profile, drift


def _anomaly_sort_key(anomaly):
    line = anomaly["line"]
    return (line is None, line or 0, anomaly["column"] or 0, anomaly["kind"])


def profile_csv(text, *, delimiter=None, null_threshold=0.5):
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report has ``dialect`` (``{"delimiter": ...}``), ``row_count``,
    ``column_count``, ``columns`` (one profile per header column, in header
    order) and ``anomalies``.  Empty or blank input yields no columns, rows
    or anomalies.
    """
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)

    records = list(_read_records(text, delimiter))
    report = {
        "dialect": {"delimiter": delimiter},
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

    seen = set()
    for index, name in enumerate(header, start=1):
        if name in seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": index,
                    "message": f"header name {name!r} is repeated",
                }
            )
        seen.add(name)

    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "message": f"expected {width} fields, found {len(fields)}",
                }
            )

    columns = []
    for position, name in enumerate(header):
        index = position + 1
        cells = []
        for line, fields in rows:
            value = fields[position] if position < len(fields) else ""
            cells.append((line, value, classify_value(value)))
        profile, drift = _profile_column(index, name, cells, len(rows))
        columns.append(profile)
        anomalies.extend(drift)
        if rows and profile["null_rate"] >= null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "line": None,
                    "column": index,
                    "message": (
                        f"column {name!r} null rate {profile['null_rate']} "
                        f"is at least {null_threshold}"
                    ),
                }
            )

    report["row_count"] = len(rows)
    report["column_count"] = width
    report["columns"] = columns
    report["anomalies"] = sorted(anomalies, key=_anomaly_sort_key)
    return report
