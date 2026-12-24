"""Profile CSV text: infer a column schema and flag data-quality anomalies.

The profiler reads CSV text with the standard library :mod:`csv` module only.
The first non-blank record is the header; every later non-blank record is a
data row.  Blank lines are skipped and never counted as rows.

Dialect
-------
When no ``delimiter`` is given it is sniffed with :class:`csv.Sniffer` from
the candidates in ``CANDIDATE_DELIMITERS``, falling back to ``","``.

Value types
-----------
Each cell is stripped and classified as the first matching type in
``TYPE_ORDER``: ``bool`` (``true``/``false``, any case), ``int``, ``float``,
``iso_date`` (``YYYY-MM-DD`` that is a real calendar date) or ``string``.
Cells matching ``NULL_TOKENS`` (case-insensitive, including the empty
string) are null.

A column's ``type`` is its dominant non-null value type (ties are broken by
``TYPE_ORDER``); ``int`` values widen into ``float`` when the column holds any
float.  A column without non-null values has type ``None``.  ``min``/``max``
are computed over the values that conform to the column type.

Anomalies
---------
* ``duplicate_headers`` -- header names used by more than one column, with
  their 1-based column positions.
* ``ragged_rows`` -- rows whose field count differs from the header's.
  Missing trailing cells are profiled as null; extra cells are ignored.
* ``high_null_columns`` -- columns whose null rate is at least
  ``null_threshold``.
* ``type_drift`` -- non-null cells that do not conform to their column type.

Line numbers are 1-based physical line numbers of the line where a record
starts, so quoted fields spanning several lines are handled.  Every list in
the report has a fixed order (columns by position, rows by line), so the
report is deterministic and JSON-serializable.
"""

import csv
import datetime
import io
import re
from collections import Counter

__all__ = [
    "CANDIDATE_DELIMITERS",
    "DEFAULT_NULL_THRESHOLD",
    "NULL_TOKENS",
    "TYPE_ORDER",
    "classify_value",
    "profile_csv",
]

CANDIDATE_DELIMITERS = ",;\t|"
DEFAULT_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPE_ORDER = ("bool", "int", "float", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_SAMPLE_SIZE = 4096


def classify_value(value):
    """Return the value type of a stripped cell, or ``None`` for a null cell."""
    if value.casefold() in NULL_TOKENS:
        return None
    if value.casefold() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _ISO_DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text):
    try:
        dialect = csv.Sniffer().sniff(
            text[:_SNIFF_SAMPLE_SIZE], delimiters=CANDIDATE_DELIMITERS
        )
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text, delimiter):
    """Yield ``(start_line, fields)`` for each non-blank CSV record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields and any(field.strip() for field in fields):
            yield start_line, fields


def _conforms(value_type, column_type):
    return value_type == column_type or (
        value_type == "int" and column_type == "float"
    )


def _dominant_type(type_counts):
    counts = Counter(type_counts)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return None
    return min(counts, key=lambda name: (-counts[name], TYPE_ORDER.index(name)))


def _convert(value, column_type):
    if column_type == "bool":
        return value.casefold() == "true"
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    return value


def _profile_column(index, name, cells, null_threshold):
    """Return ``(column_profile, drift_cells)`` for one column.

    ``cells`` is a list of ``(line, stripped_value_or_None)`` pairs, where
    ``None`` marks a cell missing from a short ragged row.
    """
    typed = []
    for line, value in cells:
        value_type = None if value is None else classify_value(value)
        typed.append((line, value, value_type))

    non_null = [(line, value, vt) for line, value, vt in typed if vt is not None]
    type_counts = Counter(vt for _, _, vt in non_null)
    column_type = _dominant_type(type_counts)
    row_count = len(cells)
    null_count = row_count - len(non_null)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0

    bounds = [
        _convert(value, column_type)
        for _, value, vt in non_null
        if _conforms(vt, column_type)
    ]
    drift = [
        {
            "line": line,
            "column": name,
            "position": index + 1,
            "expected": column_type,
            "actual": vt,
            "value": value,
        }
        for line, value, vt in non_null
        if not _conforms(vt, column_type)
    ]
    profile = {
        "position": index + 1,
        "name": name,
        "type": column_type,
        "type_counts": {t: type_counts[t] for t in TYPE_ORDER if t in type_counts},
        "null_count": null_count,
        "null_rate": null_rate,
        "high_null": bool(row_count) and null_rate >= null_threshold,
        "distinct_count": len({value for _, value, _ in non_null}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    return profile, drift


def profile_csv(text, delimiter=None, null_threshold=DEFAULT_NULL_THRESHOLD):
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = list(_read_records(text, delimiter))
    report = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "duplicate_headers": [],
            "ragged_rows": [],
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
        positions.setdefault(name, []).append(index + 1)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "positions": cols}
        for name, cols in positions.items()
        if len(cols) > 1
    ]

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(fields)}
            )

    drift = []
    for index, name in enumerate(header):
        cells = [
            (line, fields[index].strip() if index < len(fields) else None)
            for line, fields in rows
        ]
        profile, column_drift = _profile_column(index, name, cells, null_threshold)
        report["columns"].append(profile)
        drift.extend(column_drift)
        if profile["high_null"]:
            anomalies["high_null_columns"].append(
                {
                    "column": name,
                    "position": profile["position"],
                    "null_rate": profile["null_rate"],
                }
            )
    anomalies["type_drift"] = sorted(
        drift, key=lambda item: (item["line"], item["position"])
    )
    return report
