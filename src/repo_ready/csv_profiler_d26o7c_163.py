"""Profile CSV text and detect data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report describing the dialect, the
schema of every column and any anomalies found.

Dialect
-------
Unless a delimiter is given, each candidate in :data:`DELIMITERS` is used to
parse the first record and the one yielding the most fields wins; ties go to
the earlier candidate, so plain comma-separated text stays comma-separated.

Schema
------
Records that are empty or hold only whitespace are blank lines and skipped.
The first non-blank record is the header; every later non-blank record is a
data row.  Cells are stripped of surrounding whitespace and classified as
``null`` (empty or one of :data:`NULL_TOKENS`, case-insensitive), ``bool``
(``true``/``false``/``yes``/``no``), ``int``, ``float``, ``iso_date``
(``YYYY-MM-DD``, validated) or ``string``.  A column whose non-null cells mix
``int`` and ``float`` counts them all as ``float``.  The column type is the
most common kind; ties are resolved in favour of the more general kind
(``string``, then ``iso_date``, ``float``, ``int``, ``bool``).  A column with
no non-null cells is typed ``string``.

Each column reports ``null_count``, ``null_rate`` (rounded to six places),
``distinct_count`` of non-null values and ``min``/``max`` over the cells that
conform to the column type (numbers, booleans, ISO date strings or strings).
Cells missing from short rows count as nulls; extra cells are ignored.

Anomalies
---------
``ragged_rows``
    Rows whose field count differs from the header's.
``duplicate_headers``
    Header names that occur more than once, with their 0-based indices.
``high_null_columns``
    Columns whose null rate is strictly greater than ``null_threshold``,
    with the lines of their null cells.
``type_drift``
    Non-null cells whose kind does not match the column type.

All line numbers are 1-based physical lines where the record starts, so
blank lines and quoted fields spanning several lines are accounted for.
Columns are listed in header order and anomalies by line, then column.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["DELIMITERS", "NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

DELIMITERS = (",", "\t", ";", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_TRUE_TOKENS = frozenset({"true", "yes"})
_FALSE_TOKENS = frozenset({"false", "no"})
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
# Earlier entries win ties when choosing a column's dominant type.
_TIE_ORDER = ("string", "iso_date", "float", "int", "bool")


def classify_value(value: str) -> str:
    """Return ``"null"`` or one of :data:`TYPES` for a single cell."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return "null"
    if lowered in _TRUE_TOKENS or lowered in _FALSE_TOKENS:
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text) and math.isfinite(float(text)):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(text: str, column_type: str):
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() in _TRUE_TOKENS
    return text


def _read_records(text: str, delimiter: str):
    """Yield ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    previous_end = 0
    while True:
        try:
            fields = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            raise ValueError(f"line {previous_end + 1}: {exc}") from exc
        start = previous_end + 1
        previous_end = reader.line_num
        if len(fields) > 1 or (fields and fields[0].strip()):
            yield start, fields


def _sniff_delimiter(text: str) -> str:
    best, best_width = DELIMITERS[0], 0
    for candidate in DELIMITERS:
        first = next(_read_records(text, candidate), None)
        width = len(first[1]) if first else 0
        if width > best_width:
            best, best_width = candidate, width
    return best


def _column_type(kinds: Counter) -> str:
    counts = kinds.copy()
    if counts["int"] and counts["float"]:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(_TIE_ORDER, key=lambda kind: (counts[kind], -_TIE_ORDER.index(kind)))


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile ``text`` and return a deterministic, JSON-serializable report.

    The report holds ``dialect``, ``header_line``, ``row_count``, ``columns``
    (in header order) and ``anomalies``.  Empty or blank input yields a report
    with no columns, no rows and no anomalies.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = list(_read_records(text, delimiter))
    anomalies = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "indices": indices}
        for name, indices in positions.items()
        if len(indices) > 1
    ]

    for line, fields in rows:
        if len(fields) != width:
            anomalies["ragged_rows"].append({"line": line, "expected": width, "actual": len(fields)})

    for index, name in enumerate(header):
        cells = [(line, fields[index].strip() if index < len(fields) else "") for line, fields in rows]
        kinds = [classify_value(value) for _, value in cells]
        column_type = _column_type(Counter(kind for kind in kinds if kind != "null"))
        null_lines = [line for (line, _), kind in zip(cells, kinds) if kind == "null"]
        conforming = []
        for (line, value), kind in zip(cells, kinds):
            if kind == "null":
                continue
            if _matches(kind, column_type):
                conforming.append(_convert(value, column_type))
            else:
                anomalies["type_drift"].append(
                    {"line": line, "column": name, "index": index, "value": value,
                     "expected": column_type, "actual": kind}
                )
        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for (_, value), kind in zip(cells, kinds) if kind != "null"}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )
        if null_rate > null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "index": index, "null_rate": null_rate, "null_lines": null_lines}
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["index"]))
    return report
