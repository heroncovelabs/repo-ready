"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard :mod:`csv` module.  The
delimiter is sniffed from ``,``, ``;``, tab and ``|`` (falling back to ``,``)
unless one is given explicitly.  The first non-blank record is the header;
blank lines are skipped but still counted, so every reported line number is
the 1-based physical line on which a record starts, even when quoted fields
span several lines.

Schema
------
Cells are stripped of surrounding whitespace.  A cell is null when it is
empty or one of ``na``, ``n/a``, ``null`` or ``none`` (case-insensitive);
cells missing from short rows also count as null.  Every other cell is
classified as ``bool`` (``true``/``false``/``yes``/``no``), ``int``,
``float`` (finite decimal or exponent notation), ``iso_date``
(``YYYY-MM-DD``) or ``string``.

A column's type is its most frequent cell kind, with ``int`` cells counted as
``float`` when the column also holds floats; ties go to the kind seen first.
An all-null column is ``string``.  ``min``/``max`` are computed over the
cells compatible with that type (numbers for ``int``/``float``, booleans for
``bool``, ISO strings for ``iso_date``, lexicographic for ``string``).

Anomalies
---------
``duplicate_headers``
    Header names used more than once, with their 1-based positions.
``ragged_rows``
    Data rows whose field count differs from the header's.
``high_null_columns``
    Columns whose null rate exceeds ``null_threshold``, with the lines of
    their null cells.
``type_drift``
    Non-null cells whose kind is incompatible with the column type
    (``int`` is compatible with ``float``; everything is compatible with
    ``string``), sorted by line and column position.

The report contains only dicts, lists, strings, numbers, booleans and
``None``; columns follow header order and the output is fully deterministic.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["COLUMN_TYPES", "NULL_TOKENS", "profile_csv"]

COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_CHARS = 65536
_TRUE_TOKENS = frozenset({"true", "yes"})
_BOOL_TOKENS = _TRUE_TOKENS | {"false", "no"}
_INT_RE = re.compile(r"[+-]?\d+", re.ASCII)
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)


def profile_csv(text, *, delimiter=None, null_threshold=0.5):
    """Return a JSON-serializable profile report for CSV ``text``."""
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    anomalies = {
        "duplicate_headers": [],
        "ragged_rows": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    report = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    anomalies["duplicate_headers"] = [
        {"column": name, "line": header_line, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]
    anomalies["ragged_rows"] = [
        {"line": line, "expected_fields": len(header), "actual_fields": len(fields)}
        for line, fields in rows
        if len(fields) != len(header)
    ]

    drift = []
    for position, name in enumerate(header, start=1):
        cells = [
            (line, fields[position - 1].strip() if position <= len(fields) else "")
            for line, fields in rows
        ]
        column, null_lines, column_drift = _profile_column(name, position, cells)
        report["columns"].append(column)
        drift.extend(column_drift)
        if rows and column["null_rate"] > null_threshold:
            anomalies["high_null_columns"].append(
                {
                    "column": name,
                    "position": position,
                    "null_rate": column["null_rate"],
                    "lines": null_lines,
                }
            )
    anomalies["type_drift"] = sorted(drift, key=lambda d: (d["line"], d["position"]))
    return report


def _sniff_delimiter(text):
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_CHARS], delimiters=_CANDIDATE_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text, delimiter):
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    start = 1
    for fields in reader:
        if fields:
            records.append((start, fields))
        start = reader.line_num + 1
    return records


def _profile_column(name, position, cells):
    null_lines = [line for line, value in cells if value.lower() in NULL_TOKENS]
    values = [(line, value) for line, value in cells if value.lower() not in NULL_TOKENS]
    kinds = [_classify(value) for _, value in values]
    column_type = _infer_type(kinds)

    typed = []
    drift = []
    for (line, value), kind in zip(values, kinds):
        if _is_compatible(kind, column_type):
            typed.append(_convert(value, column_type))
        else:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "position": position,
                    "expected_type": column_type,
                    "actual_type": kind,
                    "value": value,
                }
            )

    column = {
        "name": name,
        "position": position,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": len(null_lines) / len(cells) if cells else 0.0,
        "distinct_count": len({value for _, value in values}),
        "min": min(typed) if typed else None,
        "max": max(typed) if typed else None,
    }
    return column, null_lines, drift


def _classify(value):
    if value.lower() in _BOOL_TOKENS:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float" if math.isfinite(float(value)) else "string"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _infer_type(kinds):
    if not kinds:
        return "string"
    has_float = "float" in kinds
    counts = Counter("float" if has_float and kind == "int" else kind for kind in kinds)
    return max(counts, key=counts.__getitem__)


def _is_compatible(kind, column_type):
    return kind == column_type or column_type == "string" or (kind, column_type) == ("int", "float")


def _convert(value, column_type):
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() in _TRUE_TOKENS
    return value
