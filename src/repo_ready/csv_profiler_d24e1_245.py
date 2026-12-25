"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard library :mod:`csv`
module only.  The first non-blank record is the header; every later
non-blank record is a data row.  Blank lines are skipped.

Dialect
-------
When no ``delimiter`` is given, :class:`csv.Sniffer` picks one of ``,``,
``;``, tab or ``|`` from the first 64 KiB of text, falling back to ``,``
when it cannot decide.

Column profiles
---------------
Each cell is stripped of surrounding whitespace.  Empty cells and the
case-insensitive markers ``na``, ``n/a``, ``null`` and ``none`` are null; a
cell missing from a short row is also null.  Other cells are classified as
``int``, ``float``, ``bool`` (``true``/``false``), ``iso_date``
(``YYYY-MM-DD``) or ``string``.

A column's ``type`` is the most common kind among its non-null cells, ties
going to the kind seen first; ``int`` cells count as ``float`` when the
column also holds floats.  A column with no non-null cells is ``string``.
``min`` and ``max`` cover the cells that match the column type (numbers as
numbers, booleans as booleans, dates and strings as strings).
``distinct_count`` counts distinct non-null cell values and ``null_rate`` is
``null_count / row_count`` rounded to six places.

Issues
------
``ragged_row``
    A data row whose field count differs from the header width.
``duplicate_header``
    A header name (after stripping) that repeats an earlier one.
``high_null``
    A column whose ``null_rate`` is at least ``null_threshold``.
``type_drift``
    A non-null cell whose kind does not match its column type.

Every issue is a dict with ``kind``, the 1-based physical ``line`` where
the record starts (header-level issues use the header line), the 1-based
``column`` index (``None`` for row-level issues) and a ``message``.  Issues
are sorted by line, column and kind; columns keep header order, so reports
are deterministic and JSON-serializable.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["DEFAULT_NULL_THRESHOLD", "NULL_MARKERS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_MARKERS = frozenset({"", "na", "n/a", "null", "none"})
DEFAULT_NULL_THRESHOLD = 0.5

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.lower() in NULL_MARKERS


def _classify(value: str) -> str:
    """Return the kind of a stripped, non-null cell value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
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


def _convert(value: str, column_type: str) -> object:
    """Convert a cell matching ``column_type`` into a comparable value."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with their 1-based start line."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    next_line = 1
    for row in reader:
        if row:
            records.append((next_line, row))
        next_line = reader.line_num + 1
    return records


def _column_type(kinds: list[str]) -> str:
    counts: dict[str, int] = {}
    for kind in kinds:
        counts[kind] = counts.get(kind, 0) + 1
    if "int" in counts and "float" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    # dicts keep insertion order, so max() resolves ties to the first-seen kind.
    return max(counts, key=lambda kind: counts[kind])


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _issue(kind: str, line: int, column: int | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict:
    """Profile CSV ``text`` and report data-quality issues.

    Returns a dict with ``dialect``, ``header_line``, ``row_count``,
    ``column_count``, ``columns`` (in header order) and ``issues``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "issues": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    names = [name.strip() for name in header]
    width = len(names)
    issues = []

    seen: set[str] = set()
    for index, name in enumerate(names, start=1):
        if name in seen:
            issues.append(
                _issue("duplicate_header", header_line, index, f"duplicate header name {name!r}")
            )
        seen.add(name)

    for line, row in rows:
        if len(row) != width:
            issues.append(
                _issue("ragged_row", line, None, f"expected {width} fields, found {len(row)}")
            )

    columns = []
    for index, name in enumerate(names, start=1):
        cells = []
        null_count = 0
        for line, row in rows:
            value = row[index - 1].strip() if index <= len(row) else ""
            if _is_null(value):
                null_count += 1
            else:
                cells.append((line, value, _classify(value)))

        column_type = _column_type([kind for _, _, kind in cells])
        bounds = []
        for line, value, kind in cells:
            if _matches(kind, column_type):
                bounds.append(_convert(value, column_type))
            else:
                issues.append(
                    _issue(
                        "type_drift",
                        line,
                        index,
                        f"column {name!r} expects {column_type}, found {kind} {value!r}",
                    )
                )

        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        if rows and null_rate >= null_threshold:
            issues.append(
                _issue(
                    "high_null",
                    header_line,
                    index,
                    f"column {name!r} null rate {null_rate} >= {null_threshold}",
                )
            )

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )

    issues.sort(key=lambda issue: (issue["line"], issue["column"] or 0, issue["kind"]))
    report.update(
        header_line=header_line,
        row_count=len(rows),
        column_count=width,
        columns=columns,
        issues=issues,
    )
    return report
