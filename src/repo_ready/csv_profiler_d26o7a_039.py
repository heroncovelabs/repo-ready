"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still count towards line
numbers, and a quoted field spanning several physical lines is reported at
the line where its record starts.  All line numbers are 1-based.

Dialect
-------
When ``delimiter`` is not given it is sniffed among ``,``, ``;``, tab and
``|`` with :class:`csv.Sniffer`, falling back to ``,``.

Schema
------
A cell is null when it is empty after stripping whitespace or is one of
``na``, ``n/a``, ``null`` or ``none`` (case-insensitive); cells missing from
a short row are null too.  Every other cell is classified as ``bool``
(``true``/``false``), ``int``, ``float`` (finite decimals or exponents),
``iso_date`` (a valid ``YYYY-MM-DD``) or ``string``.

A column's type is its most common kind, with ``int`` values counted as
``float`` when the column holds any float.  Ties, and columns without
values, resolve to ``string``.  ``min``/``max`` cover the values that
conform to the column type: numbers for ``int``/``float``, booleans for
``bool`` and strings otherwise (ISO dates order correctly as strings).

Anomalies
---------
``ragged_rows``
    Data rows whose field count differs from the header's.
``duplicate_headers``
    Header names (compared after stripping) used by more than one column.
``high_null_columns``
    Columns whose null rate exceeds ``null_threshold``, with the null lines.
``type_drift``
    Non-null cells that do not conform to their column's type.

The report is JSON-serializable, columns follow header order and every list
is in a fixed order, so identical input always yields an identical report.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_SNIFF_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+", re.ASCII)
_FLOAT_RE = re.compile(
    r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)", re.ASCII
)
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)


def _is_null(cell):
    return cell.strip().lower() in NULL_TOKENS


def _classify(value):
    """Return the kind of a stripped, non-null cell value."""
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


def _conforms(kind, column_type):
    if column_type == "string":
        return True
    if column_type == "float":
        return kind in ("int", "float")
    return kind == column_type


def _infer_type(kinds):
    counts = Counter(kinds)
    if "float" in counts:
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return "string"
    ranked = counts.most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return "string"
    return ranked[0][0]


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


def _read_records(text, delimiter):
    """Yield ``(line, fields)`` for each non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    start = 1
    for fields in reader:
        if fields:
            yield start, fields
        start = reader.line_num + 1


def profile_csv(text, *, delimiter=None, null_threshold=0.5):
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``null_threshold`` is the null rate a column must exceed to be reported
    as a high-null column.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = list(_read_records(text, delimiter))
    report = {
        "dialect": {"delimiter": delimiter},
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
    rows = records[1:]
    names = [name.strip() for name in header]
    anomalies = report["anomalies"]
    report["row_count"] = len(rows)

    positions = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies["duplicate_headers"].append(
                {"line": header_line, "name": name, "indices": indices}
            )

    for line, fields in rows:
        if len(fields) != len(names):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(names), "actual": len(fields)}
            )

    for index, name in enumerate(names):
        null_lines = []
        cells = []
        for line, fields in rows:
            cell = fields[index] if index < len(fields) else ""
            if _is_null(cell):
                null_lines.append(line)
            else:
                value = cell.strip()
                cells.append((line, value, _classify(value)))

        column_type = _infer_type(kind for _, _, kind in cells)
        bounds = []
        for line, value, kind in cells:
            if _conforms(kind, column_type):
                bounds.append(_convert(value, column_type))
            else:
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "column": name,
                        "index": index,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )

        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if null_rate > null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "index": index, "null_rate": null_rate, "lines": null_lines}
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["index"]))
    return report
