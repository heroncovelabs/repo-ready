"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still counted, so every
reported line number is the 1-based physical line on which a record starts
(a quoted field may span several lines).

Value kinds
-----------
Each cell is stripped of surrounding whitespace and classified as:

``null``
    Empty, or one of ``na``, ``n/a``, ``null``, ``none`` (case-insensitive).
``bool``
    ``true``, ``false``, ``yes`` or ``no`` (case-insensitive).
``int``
    An optionally signed run of ASCII digits.
``float``
    An optionally signed decimal with a fraction and/or exponent.
``iso_date``
    A valid calendar date written ``YYYY-MM-DD``.
``string``
    Anything else.

A column's type is its most common non-null kind, where ``int`` values count
towards ``float`` once any ``float`` value is present.  Ties go to the kind
seen first in the column.  A column without non-null values is ``string``.

Anomalies
---------
``ragged_rows``
    Data rows whose field count differs from the header.  Missing cells are
    profiled as nulls and extra cells are ignored.
``duplicate_headers``
    Header names (after stripping) used by more than one column.
``high_null_columns``
    Columns whose null rate is at least ``null_threshold``.
``type_drift``
    Non-null cells whose kind does not match the column type.

Bounds (``min``/``max``) cover only values matching the column type: numbers
for ``int``/``float``, booleans for ``bool`` and strings otherwise.  The
report holds only dicts, lists, strings, numbers, booleans and ``None``, with
columns in header order and anomalies in line and column order, so equal
input always yields an identical, JSON-serializable report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "classify_value", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_BOOL_VALUES = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 4096


def classify_value(raw):
    """Return the kind of a single cell: ``null``, ``bool``, ``int``, ``float``, ``iso_date`` or ``string``."""
    value = raw.strip()
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return "null"
    if lowered in _BOOL_VALUES:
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


def _bound_value(value, kind):
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return _BOOL_VALUES[value.lower()]
    return value


def _detect_delimiter(text):
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text, delimiter):
    """Yield ``(line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    start = 1
    for fields in reader:
        if any(field.strip() for field in fields):
            yield start, fields
        start = reader.line_num + 1


def _column_type(kinds):
    if "float" in kinds:
        kinds = ["float" if kind == "int" else kind for kind in kinds]
    # Counter keeps first-seen order and max() keeps the first maximum on ties.
    counts = Counter(kinds)
    if not counts:
        return "string"
    return max(counts, key=counts.get)


def _matches(kind, column_type):
    return kind == column_type or (kind == "int" and column_type == "float")


def _profile_column(index, name, cells, row_count, null_threshold):
    """Return ``(column_profile, drift_entries)`` for one column."""
    values = [(line, raw.strip(), classify_value(raw)) for line, raw in cells]
    present = [(line, value, kind) for line, value, kind in values if kind != "null"]
    column_type = _column_type([kind for _, _, kind in present])

    bounds = [_bound_value(value, kind) for _, value, kind in present if _matches(kind, column_type)]
    null_count = row_count - len(present)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value, _ in present}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
        "high_null": bool(row_count) and null_rate >= null_threshold,
    }
    drift = [
        {
            "line": line,
            "index": index,
            "column": name,
            "expected": column_type,
            "actual": kind,
            "value": value,
        }
        for line, value, kind in present
        if not _matches(kind, column_type)
    ]
    return profile, drift


def profile_csv(text, *, delimiter=None, null_threshold=0.5):
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` defaults to one sniffed from ``,``, ``;``, tab and ``|``
    (falling back to ``,``).  Columns whose null rate is at least
    ``null_threshold`` are reported as high-null.
    """
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")
    text = text.removeprefix("\N{BYTE ORDER MARK}")
    if delimiter is None:
        delimiter = _detect_delimiter(text)

    records = list(_read_records(text, delimiter))
    report = {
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

    (header_line, header), rows = records[0], records[1:]
    names = [name.strip() for name in header]
    width = len(names)
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions = {}
    for index, name in enumerate(names, start=1):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "indexes": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    anomalies["ragged_rows"] = [
        {"line": line, "expected": width, "actual": len(fields)}
        for line, fields in rows
        if len(fields) != width
    ]

    drift = []
    for index, name in enumerate(names, start=1):
        cells = [(line, fields[index - 1] if index <= len(fields) else "") for line, fields in rows]
        profile, column_drift = _profile_column(index, name, cells, len(rows), null_threshold)
        report["columns"].append(profile)
        drift.extend(column_drift)
        if profile["high_null"]:
            anomalies["high_null_columns"].append(
                {"index": index, "name": name, "null_rate": profile["null_rate"]}
            )
    anomalies["type_drift"] = sorted(drift, key=lambda entry: (entry["line"], entry["index"]))
    return report
