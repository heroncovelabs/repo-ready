"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only and returns a JSON-serializable report.

Dialect
-------
Unless a delimiter is given, it is chosen from ``,``, ``;``, tab and ``|``:
the candidate that splits the header record into the most fields wins, ties
going to the earlier candidate.  The first non-blank record is the header;
blank lines are skipped everywhere.

Schema
------
Cell values are stripped of surrounding whitespace.  An empty value or one of
:data:`NULL_TOKENS` (case-insensitive) is null.  Every other value is
classified, in this order, as ``bool`` (``true``/``false``), ``int``,
``float`` or ``iso_date`` (``YYYY-MM-DD``, a valid calendar date), falling
back to ``string``.

A column's type is the most frequent type among its non-null values, where
``int`` values count as ``float`` when the column also holds floats.  A tie
yields ``string``; a column with no non-null values is ``string`` as well.
``min``/``max`` are computed over values of the column type (numbers for
``int``/``float``, booleans for ``bool``, ISO strings for ``iso_date`` and
lexicographic strings for ``string``) and are ``None`` when there are none.
``distinct_count`` counts distinct non-null values and ``null_rate`` is the
fraction of null cells, rounded to six decimals.

Anomalies
---------
``ragged_rows``
    Data records whose field count differs from the header's.  They are
    excluded from the column statistics.
``duplicate_headers``
    Header names used by more than one column.
``high_null_columns``
    Columns whose null rate is strictly above ``high_null_threshold``.
``type_drift``
    Non-null cells whose type does not match the column type (``int`` cells
    are compatible with a ``float`` column; ``string`` columns never drift).

All line numbers are 1-based physical line numbers of the first line of the
record, so quoted fields spanning several lines are accounted for.  Columns
are reported in header order and anomaly lists are sorted by line and column
index, so identical input always yields an identical report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "TYPE_NAMES", "profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPE_NAMES = ("bool", "int", "float", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+", re.ASCII)
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)


def _is_null(value):
    return value.lower() in NULL_TOKENS


def _classify(value):
    """Return the type name of a stripped, non-null cell value."""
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


def _convert(value, type_name):
    """Return the comparable value used for min/max bounds."""
    if type_name == "int":
        return int(value)
    if type_name == "float":
        return float(value)
    if type_name == "bool":
        return value.lower() == "true"
    return value


def _records(text, delimiter):
    """Yield ``(line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    previous_line = 0
    for fields in reader:
        line = previous_line + 1
        previous_line = reader.line_num
        if fields:
            yield line, fields


def _detect_delimiter(text):
    best, best_width = CANDIDATE_DELIMITERS[0], 0
    for candidate in CANDIDATE_DELIMITERS:
        header = next(_records(text, candidate), None)
        width = len(header[1]) if header else 0
        if width > best_width:
            best, best_width = candidate, width
    return best


def _column_type(type_counts):
    counts = Counter(type_counts)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    ranked = counts.most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return "string"
    return ranked[0][0]


def _is_compatible(value_type, column_type):
    if column_type == "string" or value_type == column_type:
        return True
    return value_type == "int" and column_type == "float"


def _profile_column(index, name, cells, row_count, high_null_threshold):
    """Return ``(column_report, drift_entries, high_null_entry_or_None)``."""
    values = [(line, value) for line, value in cells if not _is_null(value)]
    null_lines = [line for line, value in cells if _is_null(value)]
    typed = [(line, value, _classify(value)) for line, value in values]
    column_type = _column_type(value_type for _, _, value_type in typed)

    bounds = [
        _convert(value, column_type)
        for _, value, value_type in typed
        if _is_compatible(value_type, column_type)
    ]
    null_rate = round(len(null_lines) / row_count, 6) if row_count else 0.0
    column = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in values}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    drift = [
        {
            "line": line,
            "column": name,
            "index": index,
            "expected": column_type,
            "actual": value_type,
            "value": value,
        }
        for line, value, value_type in typed
        if not _is_compatible(value_type, column_type)
    ]
    high_null = None
    if row_count and null_rate > high_null_threshold:
        high_null = {
            "column": name,
            "index": index,
            "null_rate": null_rate,
            "lines": null_lines,
        }
    return column, drift, high_null


def profile_csv(text, *, delimiter=None, high_null_threshold=0.5):
    """Profile CSV ``text`` and return a deterministic report dict.

    The report has ``dialect`` (``delimiter``, ``header_line``),
    ``row_count`` (non-blank data records), ``profiled_row_count`` (records
    with the header's width), ``columns`` in header order and ``anomalies``
    with ``ragged_rows``, ``duplicate_headers``, ``high_null_columns`` and
    ``type_drift`` lists.  Empty or blank input yields an empty profile.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _detect_delimiter(text)

    records = list(_records(text, delimiter))
    report = {
        "dialect": {"delimiter": delimiter, "header_line": None},
        "row_count": 0,
        "profiled_row_count": 0,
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
    width = len(header)
    anomalies = report["anomalies"]
    report["dialect"]["header_line"] = header_line
    report["row_count"] = len(records) - 1

    positions = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "indices": indices}
        for name, indices in sorted(positions.items(), key=lambda item: item[1][0])
        if len(indices) > 1
    ]

    rows = []
    for line, fields in records[1:]:
        if len(fields) == width:
            rows.append((line, [field.strip() for field in fields]))
        else:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(fields)}
            )
    report["profiled_row_count"] = len(rows)

    drift = []
    for index, name in enumerate(header):
        cells = [(line, fields[index]) for line, fields in rows]
        column, column_drift, high_null = _profile_column(
            index, name, cells, len(rows), high_null_threshold
        )
        report["columns"].append(column)
        drift.extend(column_drift)
        if high_null is not None:
            anomalies["high_null_columns"].append(high_null)
    anomalies["type_drift"] = sorted(drift, key=lambda entry: (entry["line"], entry["index"]))
    return report
