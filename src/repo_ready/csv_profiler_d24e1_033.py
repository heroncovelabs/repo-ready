"""Profile CSV text: dialect, column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with :mod:`csv` and returns a plain dict
that :func:`json.dumps` accepts as is.  Identical input always yields an
identical report.

Dialect
-------
The delimiter is chosen from :data:`DELIMITERS`: the one that splits the header
into at least two fields and gives the most rows the header's width, then the
widest header, then the earliest in :data:`DELIMITERS`.  A comma is assumed when
none splits the header.  The quote character is ``"`` unless the text has none
and holds a field fully enclosed in ``'``.  A leading byte order mark is ignored.

Rows and lines
--------------
The first non-blank line starts the header; later blank lines are skipped.  Line
numbers are 1-based physical lines, and a row that spans several lines (through
quoted newlines) is identified by the line it starts on.

Cells
-----
Surrounding whitespace is ignored when classifying a cell.  Cells matching
:data:`NULL_TOKENS` (case-insensitive) are null, as are the cells missing from a
short row.  Extra cells of a long row belong to no column and are not profiled.

``int``
    ASCII decimal integers.  Numbers with leading zeros, such as ``007``, are
    treated as identifiers and therefore as strings.
``float``
    Finite decimal numbers with a decimal point or an exponent.
``bool``
    ``true`` or ``false``, case-insensitive.
``iso_date``
    Valid calendar dates written ``YYYY-MM-DD``.
``string``
    Everything else.

Columns
-------
A column gets the non-string type held by more than half of its non-null cells;
cells of any other type are type drift.  Integers and floats count together as
numbers, and one float makes a numeric column ``float`` without any drift.  With
no such majority the column is ``string``, which accepts every cell.

``min`` and ``max`` cover the cells that conform to the column type and are
``None`` when there are none.  ``distinct_count`` covers all non-null cells,
comparing conforming cells by value and drifting cells by text.
"""

import csv
import io
import re
from collections import Counter
from collections.abc import Iterator
from datetime import date
from math import isfinite
from typing import Any

__all__ = ["DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")

#: Candidate delimiters, in order of preference.
DELIMITERS = (",", ";", "\t", "|")

#: Lower-case spellings of a null cell.
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})

# The digit limit keeps every accepted integer convertible to a finite float.
_INT = re.compile(r"[+-]?(?:0|[1-9][0-9]{0,307})")
_FLOAT = re.compile(
    r"[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*(?:[eE][+-]?[0-9]+)?|[eE][+-]?[0-9]+)"
    r"|\.[0-9]+(?:[eE][+-]?[0-9]+)?)"
)
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_NEWLINE = re.compile(r"\r\n|\n|\r")
_SINGLE_QUOTED = re.compile(r"(?:^|[,;\t|\r\n])'(?:[^'\r\n]|'')*'(?=[,;\t|\r\n]|$)")


def _read_rows(text: str, delimiter: str, quotechar: str) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(starting line, fields)`` for every non-blank row."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar)
    line = 1
    for row in reader:
        if row:
            yield line, row
        line = reader.line_num + 1


def _detect_dialect(text: str) -> dict[str, str | None]:
    quotechar = "'" if '"' not in text and _SINGLE_QUOTED.search(text) else '"'
    delimiter = DELIMITERS[0]
    best = (0, 0)
    for candidate in DELIMITERS:
        try:
            widths = [len(row) for _, row in _read_rows(text, candidate, quotechar)]
        except csv.Error:
            # A wrong delimiter can produce fields beyond csv's size limit.
            continue
        if not widths or widths[0] < 2:
            continue
        score = (widths.count(widths[0]), widths[0])
        if score > best:
            best = score
            delimiter = candidate
    newline = _NEWLINE.search(text)
    return {
        "delimiter": delimiter,
        "quotechar": quotechar,
        "lineterminator": newline.group() if newline else None,
    }


def _classify(cell: str) -> tuple[str, Any]:
    """Return the narrowest type of a non-null cell and its typed value."""
    token = cell.strip()
    if _INT.fullmatch(token):
        return "int", int(token)
    if _FLOAT.fullmatch(token):
        number = float(token)
        if isfinite(number):
            return "float", number
    elif token.lower() in ("true", "false"):
        return "bool", token.lower() == "true"
    elif _DATE.fullmatch(token):
        try:
            return "iso_date", date.fromisoformat(token)
        except ValueError:
            pass
    return "string", cell


def _infer_type(counts: Counter[str]) -> str:
    """Return the majority type for the per-type cell ``counts``."""
    majority = counts.total() / 2
    if counts["int"] + counts["float"] > majority:
        return "float" if counts["float"] else "int"
    for name in ("bool", "iso_date"):
        if counts[name] > majority:
            return name
    return "string"


def _to_json(value: Any, column_type: str) -> Any:
    if column_type == "float":
        return float(value)
    if column_type == "iso_date":
        return value.isoformat()
    return value


def _profile_column(
    position: int, name: str, rows: list[tuple[int, list[str]]]
) -> tuple[dict[str, Any], list[int], list[dict[str, Any]]]:
    """Return the column profile, the lines of its nulls and its type drift."""
    null_lines: list[int] = []
    cells: list[tuple[int, str, str, Any]] = []
    for line, row in rows:
        text = row[position - 1] if position <= len(row) else ""
        if text.strip().lower() in NULL_TOKENS:
            null_lines.append(line)
        else:
            cells.append((line, text, *_classify(text)))

    counts = Counter(kind for _, _, kind, _ in cells)
    column_type = _infer_type(counts)
    accepted = {"float": ("int", "float"), "string": TYPES}.get(column_type, (column_type,))

    values: list[Any] = []
    drift: list[dict[str, Any]] = []
    for line, text, kind, value in cells:
        if kind in accepted:
            values.append(text if column_type == "string" else value)
        else:
            drift.append(
                {
                    "line": line,
                    "position": position,
                    "name": name,
                    "expected_type": column_type,
                    "actual_type": kind,
                    "value": text,
                }
            )

    profile = {
        "position": position,
        "name": name,
        "type": column_type,
        "type_counts": {kind: counts[kind] for kind in TYPES},
        "null_count": len(null_lines),
        "null_rate": len(null_lines) / len(rows) if rows else 0.0,
        "distinct_count": len(set(values)) + len({entry["value"] for entry in drift}),
        "min": _to_json(min(values), column_type) if values else None,
        "max": _to_json(max(values), column_type) if values else None,
    }
    return profile, null_lines, drift


def _duplicate_headers(names: list[str], line: int) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for position, name in enumerate(names, start=1):
        positions.setdefault(name, []).append(position)
    return [
        {"line": line, "name": name, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]


def profile_csv(text: str, *, high_null_threshold: float = 0.5) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank row is the header.

    Args:
        text: The CSV document.  Anything but a ``str`` raises ``TypeError``.
        high_null_threshold: Null rate from which a column is reported as
            high-null.  Must be a number (else ``TypeError``) greater than 0
            and at most 1 (else ``ValueError``).

    Returns:
        A dict with:

        - ``dialect``: ``delimiter``, ``quotechar`` and ``lineterminator`` (the
          first line ending in the text, ``None`` if there is none);
        - ``header_line``: line of the header, ``None`` for empty input;
        - ``row_count``: number of non-blank data rows;
        - ``columns``: one profile per header field, in column order, with
          1-based ``position``, ``name`` (whitespace-trimmed), ``type``,
          ``type_counts``, ``null_count``, ``null_rate``, ``distinct_count``,
          ``min`` and ``max``;
        - ``anomalies``: ``ragged_rows`` in line order, ``duplicate_headers``
          and ``high_null_columns`` in column order, and ``type_drift`` in
          column then line order.  Each entry carries its ``line``, except
          high-null columns, which list the ``lines`` of their null cells;
        - ``ok``: true when there are no anomalies.

    Raises:
        csv.Error: If :mod:`csv` cannot parse the text, for example because a
            field exceeds :func:`csv.field_size_limit`.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise TypeError(
            f"high_null_threshold must be a number, got {type(high_null_threshold).__name__}"
        )
    if not 0 < high_null_threshold <= 1:
        raise ValueError(
            f"high_null_threshold must be greater than 0 and at most 1, got {high_null_threshold}"
        )

    text = text.removeprefix("\ufeff")
    dialect = _detect_dialect(text)
    rows = list(_read_rows(text, dialect["delimiter"], dialect["quotechar"]))
    header_line, header = rows.pop(0) if rows else (None, [])
    names = [name.strip() for name in header]

    columns: list[dict[str, Any]] = []
    high_null_columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    for position, name in enumerate(names, start=1):
        profile, null_lines, drift = _profile_column(position, name, rows)
        columns.append(profile)
        type_drift.extend(drift)
        if profile["null_rate"] >= high_null_threshold:
            high_null_columns.append(
                {
                    "position": position,
                    "name": name,
                    "null_rate": profile["null_rate"],
                    "lines": null_lines,
                }
            )

    anomalies = {
        "ragged_rows": [
            {"line": line, "expected_fields": len(names), "actual_fields": len(row)}
            for line, row in rows
            if len(row) != len(names)
        ],
        "duplicate_headers": _duplicate_headers(names, header_line) if names else [],
        "high_null_columns": high_null_columns,
        "type_drift": type_drift,
    }
    return {
        "dialect": dialect,
        "header_line": header_line,
        "row_count": len(rows),
        "columns": columns,
        "anomalies": anomalies,
        "ok": not any(anomalies.values()),
    }
