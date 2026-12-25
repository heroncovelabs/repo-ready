"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The first non-blank record is the header; every later
non-blank record is a data row.  Blank lines are skipped but still counted,
so every reported line number is the exact 1-based physical line on which
the record starts (a quoted field may span several lines).

Dialect
-------
Unless a delimiter is given, each of ``,``, ``\\t``, ``;`` and ``|`` is tried
on the header record and the one producing the most fields wins; ties keep
that order.  Quoting always uses ``"``.

Value types
-----------
Cells are stripped of surrounding whitespace.  A cell is *null* when it is
empty or one of ``na``, ``n/a``, ``null`` or ``none`` (case-insensitive).
Every other cell is classified as the first matching type of:

``bool``
    ``true`` or ``false`` (case-insensitive).
``int``
    An optionally signed run of decimal digits.
``float``
    An optionally signed decimal with a fraction and/or exponent.
``iso_date``
    A valid calendar date written as ``YYYY-MM-DD``.
``string``
    Anything else.

A column's type is its most frequent non-null cell type, where ``int`` cells
count towards ``float`` if the column holds any ``float`` cell.  Ties are
broken in the order ``int``, ``float``, ``bool``, ``iso_date``, ``string``.
A column without non-null cells is typed ``string``.

Column statistics
-----------------
``null_count`` and ``null_rate`` (rounded to six decimals) count null cells
over all data rows; cells missing from short rows count as null.
``distinct_count`` counts distinct non-null cell texts.  ``min`` and ``max``
are taken over the cells that match the column type: numbers for ``int``
and ``float``, booleans for ``bool``, and ISO text for ``iso_date`` and
``string``.  They are ``None`` when no cell matches.

Anomalies
---------
``ragged_rows``
    Data rows whose field count differs from the header's.
``duplicate_headers``
    Header names (compared after stripping) used by more than one column.
``high_null_columns``
    Columns whose ``null_rate`` is at least ``null_threshold``, with the
    lines of their null cells.
``type_drift``
    Non-null cells whose type does not match the column type.  An ``int``
    cell in a ``float`` column is not drift.

The report is a plain dict of lists, strings, numbers, booleans and
``None``, so it is JSON-serializable.  Columns are listed in header order and
anomalies by line, then column; the same input always yields the same
report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "TYPE_ORDER", "classify_value", "profile_csv"]

CANDIDATE_DELIMITERS = (",", "\t", ";", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str | None:
    """Return the type of a single cell, or ``None`` if the cell is null."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    start = reader.line_num + 1
    for row in reader:
        if row:
            records.append((start, row))
        start = reader.line_num + 1
    return records


def _detect_delimiter(text: str) -> str:
    best, best_width = CANDIDATE_DELIMITERS[0], 0
    for candidate in CANDIDATE_DELIMITERS:
        records = _read_records(text, candidate)
        width = len(records[0][1]) if records else 0
        if width > best_width:
            best, best_width = candidate, width
    return best


def _column_type(counts: Counter) -> str:
    if not counts:
        return "string"
    merged = Counter(counts)
    if merged["float"] and merged["int"]:
        merged["float"] += merged.pop("int")
    return min(
        (name for name in TYPE_ORDER if merged[name]),
        key=lambda name: (-merged[name], TYPE_ORDER.index(name)),
    )


def _matches(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or (cell_type == "int" and column_type == "float")


def _typed_value(text: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict, list[int], list[dict]]:
    """Return the column profile, the lines of its null cells and its drift cells."""
    classified = [(line, text.strip(), classify_value(text)) for line, text in cells]
    null_lines = [line for line, _, kind in classified if kind is None]
    present = [(line, text, kind) for line, text, kind in classified if kind is not None]
    column_type = _column_type(Counter(kind for _, _, kind in present))
    matching = [_typed_value(text, column_type) for _, text, kind in present if _matches(kind, column_type)]
    null_count = len(null_lines) + (row_count - len(cells))
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({text for _, text, _ in present}),
        "min": min(matching) if matching else None,
        "max": max(matching) if matching else None,
    }
    drift = [
        {
            "line": line,
            "index": index,
            "column": name,
            "expected": column_type,
            "actual": kind,
            "value": text,
        }
        for line, text, kind in present
        if not _matches(kind, column_type)
    ]
    return profile, null_lines, drift


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report."""
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "header": [],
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

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report.update(header_line=header_line, header=header, row_count=len(rows))

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "indexes": indexes}
        for name, indexes in sorted(positions.items(), key=lambda item: item[1][0])
        if len(indexes) > 1
    ]

    anomalies["ragged_rows"] = [
        {"line": line, "expected": len(header), "actual": len(row)}
        for line, row in rows
        if len(row) != len(header)
    ]

    drift: list[dict] = []
    for index, name in enumerate(header):
        cells = [(line, row[index]) for line, row in rows if index < len(row)]
        profile, null_lines, column_drift = _profile_column(index, name, cells, len(rows))
        report["columns"].append(profile)
        drift.extend(column_drift)
        if rows and profile["null_rate"] >= null_threshold:
            missing = [line for line, row in rows if index >= len(row)]
            anomalies["high_null_columns"].append(
                {
                    "index": index,
                    "name": name,
                    "null_rate": profile["null_rate"],
                    "lines": sorted(null_lines + missing),
                }
            )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["index"]))
    return report
