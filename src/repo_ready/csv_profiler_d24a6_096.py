"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only and returns a JSON-serializable report.

Dialect
-------
The delimiter is sniffed with :class:`csv.Sniffer` among ``,``, ``;``, tab
and ``|`` unless given explicitly; it falls back to ``,``.

Schema
------
The first non-blank record is the header.  Blank lines are ignored.  Each
data cell is stripped of surrounding whitespace and classified as one of
``int``, ``float``, ``bool`` (``true``/``false``, case-insensitive),
``iso_date`` (a valid ``YYYY-MM-DD`` calendar date) or ``string``.  Cells
matching a null token (empty, ``null``, ``none``, ``na``, ``n/a``;
case-insensitive) are nulls, as are cells missing from short rows.  Extra
cells beyond the header width are not profiled.

A column's type is the kind with the most non-null values, where ``int``
values also count towards ``float``; ties are broken in the order ``int``,
``float``, ``bool``, ``iso_date``, ``string``.  A column whose non-null
values are all ``int`` or ``float`` is therefore ``float``, and a column
without non-null values is ``string``.  ``min`` and ``max`` are computed over
the values compatible with the column type: numbers for ``int``/``float``,
booleans for ``bool`` and strings otherwise (ISO dates sort chronologically
as strings).

Anomalies
---------
``ragged_row``
    A data record whose field count differs from the header's.
``duplicate_header``
    A header name repeated after its first occurrence.
``high_null``
    A column whose null rate is at least ``high_null_threshold``.
``type_drift``
    A non-null cell whose kind is not compatible with its column type
    (``int`` cells are compatible with ``float`` columns).

Every issue carries the 1-based physical ``line`` where its record starts
(the header line for column-level issues) and the 1-based column
``position`` (``None`` for row-level issues).  Columns keep header order and
issues are sorted by line, kind and position, so reports are deterministic.
"""

import csv
import io
import re
from datetime import date
from typing import Any, Dict, Iterator, List, Optional, Tuple

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
ISSUE_ORDER = ("duplicate_header", "high_null", "ragged_row", "type_drift")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
SNIFF_DELIMITERS = ",;\t|"
SNIFF_SAMPLE_SIZE = 8192

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify(value: str) -> str:
    """Return the kind of a stripped, non-null cell value."""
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


def is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def _compatible(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _infer_type(kind_counts: Dict[str, int]) -> str:
    if not kind_counts:
        return "string"
    if set(kind_counts) == {"int"}:
        return "int"
    scores = dict(kind_counts)
    scores["float"] = scores.get("float", 0) + scores.get("int", 0)
    return max(TYPE_ORDER, key=lambda kind: (scores.get(kind, 0), -TYPE_ORDER.index(kind)))


def _bound_value(value: str, column_type: str) -> Any:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:SNIFF_SAMPLE_SIZE], delimiters=SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _records(text: str, delimiter: str) -> Iterator[Tuple[int, List[str]]]:
    """Yield ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields:
            yield start_line, fields


def _issue(kind: str, line: int, position: Optional[int], column: Optional[str], message: str) -> Dict[str, Any]:
    return {"kind": kind, "line": line, "position": position, "column": column, "message": message}


def profile_csv(
    text: str,
    *,
    delimiter: Optional[str] = None,
    high_null_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text) if text.strip() else ","
    report: Dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "issues": [],
    }
    records = _records(text, delimiter)
    header_record = next(records, None)
    if header_record is None:
        return report
    header_line, header = header_record
    width = len(header)
    issues: List[Dict[str, Any]] = []

    first_seen: Dict[str, int] = {}
    for position, name in enumerate(header, start=1):
        if name in first_seen:
            issues.append(
                _issue(
                    "duplicate_header",
                    header_line,
                    position,
                    name,
                    f"header {name!r} duplicates column {first_seen[name]}",
                )
            )
        else:
            first_seen[name] = position

    # Per column: list of (line, stripped value, kind) for non-null cells.
    cells: List[List[Tuple[int, str, str]]] = [[] for _ in header]
    null_counts = [0] * width
    row_count = 0
    for line, fields in records:
        row_count += 1
        if len(fields) != width:
            issues.append(
                _issue("ragged_row", line, None, None, f"expected {width} fields, got {len(fields)}")
            )
        for index in range(width):
            raw = fields[index] if index < len(fields) else ""
            if is_null(raw):
                null_counts[index] += 1
                continue
            value = raw.strip()
            cells[index].append((line, value, classify(value)))

    columns = []
    for index, name in enumerate(header):
        position = index + 1
        kind_counts: Dict[str, int] = {}
        for _, _, kind in cells[index]:
            kind_counts[kind] = kind_counts.get(kind, 0) + 1
        column_type = _infer_type(kind_counts)
        bounds = []
        for line, value, kind in cells[index]:
            if _compatible(kind, column_type):
                bounds.append(_bound_value(value, column_type))
            else:
                issues.append(
                    _issue(
                        "type_drift",
                        line,
                        position,
                        name,
                        f"expected {column_type}, got {kind} value {value!r}",
                    )
                )
        null_rate = round(null_counts[index] / row_count, 6) if row_count else 0.0
        if row_count and null_rate >= high_null_threshold:
            issues.append(
                _issue(
                    "high_null",
                    header_line,
                    position,
                    name,
                    f"null rate {null_rate} is at least {high_null_threshold}",
                )
            )
        columns.append(
            {
                "position": position,
                "name": name,
                "type": column_type,
                "type_counts": {kind: kind_counts[kind] for kind in TYPE_ORDER if kind in kind_counts},
                "null_count": null_counts[index],
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells[index]}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )

    issues.sort(key=lambda issue: (issue["line"], ISSUE_ORDER.index(issue["kind"]), issue["position"] or 0))
    report.update(header_line=header_line, row_count=row_count, columns=columns, issues=issues)
    return report
