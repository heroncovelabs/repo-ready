"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
first non-blank record is the header; every following non-blank record is a
data row.  Blank lines are skipped.

Dialect
-------
Unless a ``delimiter`` is given, it is sniffed with :class:`csv.Sniffer`
among ``,``, ``;``, tab and ``|``, falling back to ``,``.

Column profile
--------------
Cells are stripped of surrounding whitespace.  A cell is null when it is
empty or one of ``null``, ``none``, ``na``, ``n/a`` (case-insensitive); cells
missing from short rows are null as well.  Each non-null cell is classified
as ``int``, ``float``, ``bool`` (``true``/``false``), ``iso_date``
(``YYYY-MM-DD``) or ``string``.  A column's type is its most common kind,
where ``int`` cells count towards ``float`` once the column holds any float;
ties go to the earlier kind in :data:`TYPES`.  An all-null column is
``string``.  ``min``/``max`` are taken over the cells that conform to the
column type (numbers for ``int``/``float``, booleans for ``bool``, ISO
strings for ``iso_date`` and ``string``) and are ``None`` when there are none.
``null_rate`` is rounded to six decimals.

Anomalies
---------
``ragged_rows``
    A data row whose cell count differs from the header's.
``duplicate_headers``
    A header name (after stripping) used by more than one column.
``high_null_columns``
    A column whose ``null_rate`` is at least ``high_null_threshold``
    (only reported when there is at least one data row).
``type_drift``
    A non-null cell whose kind does not conform to its column type.

Every line number is the 1-based physical line on which the record starts.
The report holds only dicts, lists, strings, numbers, booleans and ``None``,
columns are in header order and anomalies are sorted by line and column, so
the output is deterministic and JSON-serializable.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})

_SNIFF_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value):
    return value.lower() in NULL_TOKENS


def _kind(value):
    """Return the type name of a non-null, stripped cell."""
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


def _conforms(kind, column_type):
    return kind == column_type or (kind == "int" and column_type == "float")


def _column_type(kinds):
    counts = Counter(kinds)
    if not counts:
        return "string"
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    return max(TYPES, key=lambda name: (counts[name], -TYPES.index(name)))


def _convert(value, column_type):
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


def _records(text, delimiter):
    """Yield ``(start_line, cells)`` for each non-blank CSV record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row:
            yield start_line, row


def _profile_column(index, name, cells, row_count):
    non_null = [(line, value) for line, value in cells if not _is_null(value)]
    values = [value for _, value in non_null]
    kinds = [_kind(value) for value in values]
    column_type = _column_type(kinds)
    conforming = [
        _convert(value, column_type)
        for value, kind in zip(values, kinds)
        if _conforms(kind, column_type)
    ]
    null_count = row_count - len(values)
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len(set(values)),
        "min": min(conforming) if conforming else None,
        "max": max(conforming) if conforming else None,
    }
    drift = [
        {
            "line": line,
            "column": index,
            "name": name,
            "value": value,
            "expected": column_type,
            "actual": kind,
        }
        for (line, value), kind in zip(non_null, kinds)
        if not _conforms(kind, column_type)
    ]
    return profile, drift


def profile_csv(text, *, delimiter=None, high_null_threshold=0.5):
    """Return a deterministic, JSON-serializable profile of CSV ``text``."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = list(_records(text, delimiter))
    report = {
        "dialect": {"delimiter": delimiter},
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
    header = [name.strip() for name in header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "columns": indices}
        for name, indices in sorted(positions.items(), key=lambda item: item[1][0])
        if len(indices) > 1
    ]

    for line, row in rows:
        if len(row) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(row)}
            )

    drift = []
    for index, name in enumerate(header):
        cells = [
            (line, row[index].strip() if index < len(row) else "")
            for line, row in rows
        ]
        profile, column_drift = _profile_column(index, name, cells, len(rows))
        report["columns"].append(profile)
        drift.extend(column_drift)
        if rows and profile["null_rate"] >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {
                    "column": index,
                    "name": name,
                    "null_rate": profile["null_rate"],
                }
            )
    anomalies["type_drift"] = sorted(
        drift, key=lambda item: (item["line"], item["column"])
    )
    return report
