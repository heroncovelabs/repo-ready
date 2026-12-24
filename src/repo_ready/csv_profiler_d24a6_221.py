"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
first non-blank record is the header; every later non-blank record is a data
row.  Blank lines are ignored.

Dialect
-------
When no ``delimiter`` is given, each candidate in :data:`CANDIDATE_DELIMITERS`
is tried on the header record and the one producing the most fields wins
(ties go to the earlier candidate).  The chosen delimiter is reported.

Column profile
--------------
Cells are stripped of surrounding whitespace.  A cell is null when it is empty
or matches one of :data:`NULL_TOKENS` (case-insensitive); cells missing from a
short row are null too.  Every other cell is classified as ``int``, ``float``,
``bool`` (``true``/``false``), ``iso_date`` (a valid ``YYYY-MM-DD``) or
``string``.

A column's ``type`` is its most frequent kind, where ``int`` values count
towards ``float`` once any ``float`` is present.  Ties prefer ``string``, then
the order ``int``, ``float``, ``bool``, ``iso_date``.  A column without
non-null values is ``string``.  ``min`` and ``max`` are computed over values
conforming to the type: numbers for ``int``/``float``, ``false``/``true`` for
``bool`` and lexical order for ``iso_date`` and ``string``.  ``null_rate`` is
the share of data rows with a null cell, rounded to six decimals, and
``distinct_count`` counts distinct non-null values.

Issues
------
``ragged_row``
    A data row whose field count differs from the header's.
``duplicate_header``
    A header name used by more than one column; ``positions`` are 1-based.
``high_null``
    A column whose ``null_rate`` is at least ``null_threshold``;
    ``null_lines`` lists the lines holding its null cells.
``type_drift``
    A non-null cell that does not conform to its column's type.

Every ``line`` is the 1-based physical line on which the record starts, so
quoted fields spanning several lines are accounted for.  Column-level issues
(``duplicate_header`` and ``high_null``) point at the header line.  Columns
are listed in header order and issues are sorted by line, column position and
kind, so the report is deterministic and JSON-serializable.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOLS = {"true": True, "false": False}
_TIE_ORDER = ("string",) + TYPES[:-1]
_ISSUE_ORDER = ("duplicate_header", "high_null", "ragged_row", "type_drift")


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _classify(value: str) -> str:
    """Return the kind of a stripped, non-null cell."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if value.lower() in _BOOLS:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or column_type == "string" or (kind, column_type) == ("int", "float")


def _convert(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOLS[value.lower()]
    return value


def _infer_type(counts: Counter) -> str:
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return "string"
    return max(_TIE_ORDER, key=lambda kind: (counts[kind], -_TIE_ORDER.index(kind)))


def _detect_delimiter(text: str) -> str:
    best, best_width = CANDIDATE_DELIMITERS[0], 0
    for candidate in CANDIDATE_DELIMITERS:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=candidate)
        header = next((row for row in reader if row), [])
        if len(header) > best_width:
            best, best_width = candidate, len(header)
    return best


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for row in reader:
        if row:
            records.append((previous_end + 1, [field.strip() for field in row]))
        previous_end = reader.line_num
    return records


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str | None]], null_threshold: float, header_line: int
) -> tuple[dict, list[dict]]:
    values = [(line, value) for line, value in cells if value is not None]
    null_lines = [line for line, value in cells if value is None]
    kinds = [(line, value, _classify(value)) for line, value in values]
    column_type = _infer_type(Counter(kind for _, _, kind in kinds))

    issues = []
    bounded = []
    for line, value, kind in kinds:
        if _conforms(kind, column_type):
            bounded.append(_convert(value, column_type))
        else:
            issues.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "position": index + 1,
                    "expected": column_type,
                    "found": kind,
                    "value": value,
                }
            )

    null_rate = round(len(null_lines) / len(cells), 6) if cells else 0.0
    if cells and null_rate >= null_threshold:
        issues.append(
            {
                "kind": "high_null",
                "line": header_line,
                "column": name,
                "position": index + 1,
                "null_rate": null_rate,
                "null_lines": null_lines,
            }
        )

    profile = {
        "position": index + 1,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in values}),
        "min": min(bounded) if bounded else None,
        "max": max(bounded) if bounded else None,
    }
    return profile, issues


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and report its schema and data-quality issues.

    ``delimiter`` overrides delimiter detection.  Columns whose null rate is at
    least ``null_threshold`` (a fraction between 0 and 1) are flagged.
    """
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "issues": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    issues = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index + 1)
    for name, places in positions.items():
        if len(places) > 1:
            issues.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "position": places[0],
                    "positions": places,
                }
            )

    for line, row in rows:
        if len(row) != len(header):
            issues.append({"kind": "ragged_row", "line": line, "expected": len(header), "found": len(row)})

    for index, name in enumerate(header):
        cells = []
        for line, row in rows:
            value = row[index] if index < len(row) else ""
            cells.append((line, None if _is_null(value) else value))
        profile, column_issues = _profile_column(index, name, cells, null_threshold, header_line)
        report["columns"].append(profile)
        issues.extend(column_issues)

    issues.sort(key=lambda issue: (issue["line"], issue.get("position", 0), _ISSUE_ORDER.index(issue["kind"])))
    report["issues"] = issues
    return report
