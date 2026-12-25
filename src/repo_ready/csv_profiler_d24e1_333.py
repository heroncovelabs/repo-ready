"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

The first non-empty record is the header; every later record is a data row.
Parsing uses only the standard library :mod:`csv` module.

Dialect
-------
Unless given explicitly, the delimiter is the candidate (``,``, ``;``, tab,
``|``) that splits the header into the most fields; ties go to the earlier
candidate and a single-field header falls back to ``,``.

Values
------
Cells are stripped of surrounding whitespace.  A cell is null when it
case-insensitively matches one of ``null_tokens`` (by default the empty
string, ``na``, ``n/a``, ``null``, ``none`` and ``nan``).  Cells missing from
short rows count as null; extra cells of long rows are ignored.  Every
non-null cell is classified as the first matching kind of ``int``, ``float``,
``bool`` (``true``/``false``/``yes``/``no``), ``iso_date`` (``YYYY-MM-DD``) or
``string``.

A column's type is the non-string type that a strict majority of its
non-null values conform to (``int`` values conform to ``float``); otherwise
it is ``string``.  Non-null values that do not conform are type drift and are
excluded from the ``min``/``max`` bounds.  Bounds are numbers for numeric
columns, booleans for ``bool`` columns and strings otherwise.

Anomalies
---------
``duplicate_headers``
    Header names (after stripping) used by more than one column.
``ragged_rows``
    Data rows whose field count differs from the header's.
``high_null_columns``
    Columns whose null rate is at least ``high_null_threshold``.
``type_drift``
    Cells whose value does not conform to the column type.

All line numbers are 1-based physical lines where the record starts, so
blank lines and multi-line quoted fields are accounted for.  Column
``index`` values are 0-based positions.  The report contains only dicts,
lists, strings, numbers, booleans and ``None``; columns follow header order
and anomalies are sorted by line and column, so output is deterministic.
"""

import csv
import io
import re
from datetime import date
from typing import Callable, Iterable

TYPES = ("int", "float", "bool", "iso_date", "string")
DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none", "nan"})
DELIMITER_CANDIDATES = (",", ";", "\t", "|")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOLS = {"true": True, "false": False, "yes": True, "no": False}

_PARSERS: dict[str, Callable[[str], object]] = {
    "int": int,
    "float": float,
    "bool": lambda value: _BOOLS[value.lower()],
    "iso_date": str,
    "string": str,
}

Row = tuple[int, list[str]]


def _records(text: str, delimiter: str) -> list[Row]:
    """Return ``(start_line, cells)`` for every non-empty CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for cells in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if cells:
            records.append((start_line, cells))
    return records


def _detect_delimiter(text: str) -> str:
    best, best_width = ",", 1
    for candidate in DELIMITER_CANDIDATES:
        records = _records(text, candidate)
        width = len(records[0][1]) if records else 0
        if width > best_width:
            best, best_width = candidate, width
    return best


def _line_terminator(text: str) -> str:
    if "\r\n" in text:
        return "\r\n"
    if "\r" in text:
        return "\r"
    return "\n"


def _classify(value: str) -> str:
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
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
    return (
        kind == column_type
        or column_type == "string"
        or (kind == "int" and column_type == "float")
    )


def _infer_type(kinds: list[str]) -> str:
    best, best_score = "string", 0
    for candidate in TYPES[:-1]:
        score = sum(_conforms(kind, candidate) for kind in kinds)
        if score > best_score:
            best, best_score = candidate, score
    return best if best_score * 2 > len(kinds) else "string"


def _profile_column(
    index: int, name: str, rows: list[Row], null_tokens: frozenset[str]
) -> tuple[dict, list[int], list[dict]]:
    cells = [
        (line, row[index].strip() if index < len(row) else "") for line, row in rows
    ]
    null_lines = [line for line, value in cells if value.lower() in null_tokens]
    values = [
        (line, value, _classify(value))
        for line, value in cells
        if value.lower() not in null_tokens
    ]
    column_type = _infer_type([kind for _, _, kind in values])
    parse = _PARSERS[column_type]
    bounds = [parse(value) for _, value, kind in values if _conforms(kind, column_type)]
    drift = [
        {
            "line": line,
            "column": name,
            "index": index,
            "expected": column_type,
            "actual": kind,
            "value": value,
        }
        for line, value, kind in values
        if not _conforms(kind, column_type)
    ]
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "count": len(cells),
        "null_count": len(null_lines),
        "null_rate": round(len(null_lines) / len(cells), 6) if cells else 0.0,
        "distinct_count": len({value for _, value, _ in values}),
        "min": min(bounds, default=None),
        "max": max(bounds, default=None),
    }
    return profile, null_lines, drift


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: Iterable[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    nulls = frozenset(token.strip().lower() for token in null_tokens)
    delimiter = delimiter or _detect_delimiter(text)
    records = _records(text, delimiter)
    header_line, header = records[0] if records else (None, [])
    rows = records[1:]
    names = [name.strip() for name in header]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"line": header_line, "name": name, "indexes": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]
    ragged_rows = [
        {"line": line, "expected": len(names), "actual": len(row)}
        for line, row in rows
        if len(row) != len(names)
    ]

    columns, high_null_columns, type_drift = [], [], []
    for index, name in enumerate(names):
        profile, null_lines, drift = _profile_column(index, name, rows, nulls)
        columns.append(profile)
        type_drift.extend(drift)
        if rows and len(null_lines) / len(rows) >= high_null_threshold:
            high_null_columns.append(
                {
                    "column": name,
                    "index": index,
                    "null_rate": profile["null_rate"],
                    "lines": null_lines,
                }
            )
    type_drift.sort(key=lambda item: (item["line"], item["index"]))

    return {
        "dialect": {
            "delimiter": delimiter,
            "quotechar": '"',
            "line_terminator": _line_terminator(text),
        },
        "header_line": header_line,
        "row_count": len(rows),
        "column_count": len(names),
        "columns": columns,
        "anomalies": {
            "duplicate_headers": duplicate_headers,
            "ragged_rows": ragged_rows,
            "high_null_columns": high_null_columns,
            "type_drift": type_drift,
        },
    }
