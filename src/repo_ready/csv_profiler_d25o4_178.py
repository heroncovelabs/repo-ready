"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

The profiler reads CSV text with the standard library :mod:`csv` module only.
The first non-blank record is the header; every later non-blank record is a
data row.  Blank or whitespace-only lines are skipped but still count towards
line numbers.

Dialect
-------
Unless a delimiter is given, it is chosen from ``,``, ``;``, tab and ``|``
as the one that splits the header into the most fields (ties go to the
earlier candidate, so single-column input uses ``,``).

Column profiles
---------------
Each cell is stripped of surrounding whitespace and classified as ``null``
(empty or one of :data:`NULL_TOKENS`, case-insensitive), ``bool``
(``true``/``false``/``yes``/``no``), ``int``, ``float`` (finite decimal or
exponent notation), ``iso_date`` (a valid ``YYYY-MM-DD`` calendar date) or
``string``.  Cells missing from short rows count as nulls.

A column's type is the most common non-null kind, where ``int`` values count
towards ``float`` once the column holds any float.  Every value is a valid
string, so a tie for the most common kind, or a column with no non-null
values, yields ``string``.  ``min`` and ``max`` are taken over the values that
match the column type (numbers, booleans, or ISO date / string text compared
lexicographically) and are ``None`` when there are none.  ``null_rate`` is
nulls divided by data rows, rounded to six places; ``distinct_count`` counts
distinct non-null values.

Anomalies
---------
``duplicate_header``
    A header name (after stripping) already used by an earlier column.
``ragged_row``
    A data row whose field count differs from the header's.
``type_drift``
    A non-null cell whose kind does not match its column type.
``high_null``
    A column whose ``null_rate`` is at least ``null_threshold``; it lists
    the lines holding the nulls.

Line numbers are 1-based physical lines where the record starts, so quoted
fields spanning several lines are reported at their first line.  Column
indexes are 1-based.  Anomalies are sorted by line, column and kind, with
column-level ``high_null`` entries last.  Reports contain only dicts, lists,
strings, numbers, booleans and ``None``, so they are JSON-serializable and
deterministic for a given input.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "classify_value", "profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_BOM = chr(0xFEFF)
_TRUE_TOKENS = frozenset({"true", "yes"})
_FALSE_TOKENS = frozenset({"false", "no"})
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str:
    """Return the kind of a single (unstripped) cell value."""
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


def _parse_value(text: str, kind: str) -> object:
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "bool":
        return text.lower() in _TRUE_TOKENS
    return text


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    lines_read = 0
    for fields in reader:
        start_line = lines_read + 1
        lines_read = reader.line_num
        if len(fields) > 1 or (fields and fields[0].strip()):
            records.append((start_line, fields))
    return records


def _detect_delimiter(text: str) -> str:
    best, best_count = CANDIDATE_DELIMITERS[0], 0
    for candidate in CANDIDATE_DELIMITERS:
        records = _read_records(text, candidate)
        count = len(records[0][1]) if records else 0
        if count > best_count:
            best, best_count = candidate, count
    return best


def _column_type(kinds: list[str]) -> str:
    counts: dict[str, int] = {}
    for kind in kinds:
        counts[kind] = counts.get(kind, 0) + 1
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    top = max(counts.values())
    leaders = [kind for kind, count in counts.items() if count == top]
    return leaders[0] if len(leaders) == 1 else "string"


def _matches(kind: str, column_type: str) -> bool:
    return column_type in ("string", kind) or (column_type == "float" and kind == "int")


def profile_csv(
    text: str, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` overrides dialect detection.  Columns whose null rate is at
    least ``null_threshold`` are reported as ``high_null``.
    """
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter},
        "row_count": max(len(records) - 1, 0),
        "column_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    names = [name.strip() for name in header]
    report["column_count"] = len(names)
    anomalies = report["anomalies"]

    first_index: dict[str, int] = {}
    for index, name in enumerate(names, start=1):
        if name in first_index:
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "column": index,
                "name": name,
                "first_column": first_index[name],
            })
        else:
            first_index[name] = index

    for line, fields in rows:
        if len(fields) != len(names):
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "column": None,
                "expected": len(names),
                "found": len(fields),
            })

    for index, name in enumerate(names, start=1):
        cells = [
            (line, fields[index - 1].strip() if index <= len(fields) else "")
            for line, fields in rows
        ]
        kinds = [classify_value(value) for _, value in cells]
        column_type = _column_type([kind for kind in kinds if kind != "null"])
        null_lines = [line for (line, _), kind in zip(cells, kinds) if kind == "null"]
        distinct = {value for (_, value), kind in zip(cells, kinds) if kind != "null"}
        matching = []
        for (line, value), kind in zip(cells, kinds):
            if kind == "null":
                continue
            if _matches(kind, column_type):
                matching.append(_parse_value(value, column_type))
            else:
                anomalies.append({
                    "kind": "type_drift",
                    "line": line,
                    "column": index,
                    "name": name,
                    "expected": column_type,
                    "found": kind,
                    "value": value,
                })
        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        report["columns"].append({
            "index": index,
            "name": name,
            "type": column_type,
            "null_count": len(null_lines),
            "null_rate": null_rate,
            "distinct_count": len(distinct),
            "min": min(matching) if matching else None,
            "max": max(matching) if matching else None,
        })
        if rows and null_rate >= null_threshold:
            anomalies.append({
                "kind": "high_null",
                "line": None,
                "column": index,
                "name": name,
                "null_rate": null_rate,
                "lines": null_lines,
            })

    anomalies.sort(
        key=lambda item: (
            item["line"] is None,
            item["line"] or 0,
            item["column"] or 0,
            item["kind"],
        )
    )
    return report
