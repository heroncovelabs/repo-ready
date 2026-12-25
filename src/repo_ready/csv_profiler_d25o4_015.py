"""Profile CSV text: dialect, column schema and data-quality anomalies.

Parsing
-------
The first non-blank record is the header; blank lines before it are skipped.
Every later record is a data row.  A blank line is a ragged row with zero
fields, except in a single-column file where it is one null value.  Line numbers
are 1-based physical lines and point at the line on which a record starts, so
they stay exact after quoted fields that span several lines.

Unless given, the delimiter is chosen from ``,``, ``;``, tab and ``|``: among
those that split the header into two or more fields, the one with the most data
rows matching the header width wins, then the wider header, then the earlier
candidate.  A comma is used when none splits the header.

Values and types
----------------
A cell is null when it is empty or only whitespace; cells missing from a short
row are null too, and extra cells in a long row are ignored.  Other cells are
classified without trimming as ``int``, ``float`` (finite decimal or exponent
notation), ``bool`` (``true``/``false`` in any case), ``iso_date`` (a real
``YYYY-MM-DD`` calendar date) or ``string``.

A column takes the type held by more than half of its non-null values, where
integers count as floats if the column also has a float.  Without such a
majority, or without any non-null value, the column is ``string``.  A non-null
value that does not fit a non-``string`` column type is reported as type drift.

``min`` and ``max`` cover the values that fit the column type (strings compare
by code point) and are ``None`` when there are none.  ``distinct_count`` counts
distinct non-null cell texts.  ``null_rate`` is rounded to six decimal places.

Only the Python standard library is used; results are fully deterministic.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["DELIMITERS", "profile_csv"]

DELIMITERS = (",", ";", "\t", "|")

_INT = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for the header and every data row."""
    lines = io.StringIO(text, newline="").readlines()
    # The reader silently closes a quoted field left open at end of input, so
    # add a sentinel line: it stays a record of its own only if every quote closed.
    reader = csv.reader([*lines, "end"], delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    line = 1
    try:
        for fields in reader:
            if records or fields:
                records.append((line, fields))
            line = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"invalid CSV at line {line}: {exc}") from exc
    last_line = records.pop()[0]
    if last_line <= len(lines):
        raise ValueError(f"invalid CSV at line {last_line}: unterminated quoted field")
    if records and len(records[0][1]) == 1:
        records = [(start, fields or [""]) for start, fields in records]
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter that best explains ``text``."""
    best = DELIMITERS[0]
    best_score = (-1, 0)
    for delimiter in DELIMITERS:
        try:
            records = _read_records(text, delimiter)
        except ValueError:
            continue
        if not records or len(records[0][1]) < 2:
            continue
        width = len(records[0][1])
        score = (sum(len(fields) == width for _, fields in records[1:]), width)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _classify(value: str) -> str:
    """Return the type name of one non-null cell."""
    if _FLOAT.fullmatch(value):
        if not math.isfinite(float(value)):
            return "string"
        if not _INT.fullmatch(value):
            return "float"
        try:
            int(value)
        except ValueError:  # exceeds the interpreter's integer digit limit
            return "string"
        return "int"
    if value.lower() in ("true", "false"):
        return "bool"
    if _ISO_DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(kinds: list[str]) -> str:
    """Return the majority type of the non-null cell types in a column."""
    counts = Counter(kinds)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    for kind, count in counts.items():
        if count * 2 > len(kinds):
            return kind
    return "string"


def _fits(kind: str, column_type: str) -> bool:
    return column_type in ("string", kind) or (column_type == "float" and kind == "int")


def _convert(value: str, column_type: str) -> int | float | bool | str:
    """Convert a fitting cell to the JSON value used for bounds."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _profile_column(
    name: str, position: int, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict, list[dict]]:
    """Profile one column from its ``(line, value)`` non-null cells."""
    typed = [(line, value, _classify(value)) for line, value in cells]
    column_type = _column_type([kind for _, _, kind in typed])
    bounds = [_convert(value, column_type) for _, value, kind in typed if _fits(kind, column_type)]
    drift = [
        {
            "line": line,
            "column": name,
            "position": position,
            "expected": column_type,
            "actual": kind,
            "value": value,
        }
        for line, value, kind in typed
        if not _fits(kind, column_type)
    ]
    null_count = row_count - len(cells)
    column = {
        "name": name,
        "position": position,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, value in cells}),
        "min": min(bounds, default=None),
        "max": max(bounds, default=None),
    }
    return column, drift


def profile_csv(
    text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5
) -> dict:
    """Profile the CSV document held in ``text``.

    Args:
        text: CSV content.  Raises ``TypeError`` when it is not a ``str`` and
            ``ValueError`` when :mod:`csv` cannot parse it or a quoted field
            is still open at the end of the text.
        delimiter: Field delimiter, or ``None`` to detect it.  Must be a single
            character other than a double quote, CR or LF: other types raise
            ``TypeError`` and other strings raise ``ValueError``.
        high_null_threshold: A column is high-null when the file has data rows
            and the column's null fraction is at least this value.  Must be a
            number (``bool`` is rejected, ``TypeError``) from ``0`` to ``1``
            (``ValueError``).

    Returns:
        A JSON-serializable dict with ``dialect`` (``delimiter`` and
        ``quotechar``), ``header_line`` (``None`` for empty input),
        ``row_count``, ``column_count``, ``columns`` (in column order),
        ``anomalies`` and ``ok`` (true when there are no anomalies).
        ``anomalies`` holds ``duplicate_headers`` and ``high_null_columns``
        (column order, ``line`` is the header line), ``ragged_rows`` (line
        order) and ``type_drift`` (column order, then line).
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be a str, got {type(delimiter).__name__}")
        if len(delimiter) != 1 or delimiter in '"\r\n':
            raise ValueError(f"invalid delimiter: {delimiter!r}")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        kind = type(high_null_threshold).__name__
        raise TypeError(f"high_null_threshold must be a number, got {kind}")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be from 0 to 1, got {high_null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    header_line, header = records[0] if records else (None, [])
    rows = records[1:]

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    duplicates = [
        {"name": name, "positions": found, "line": header_line}
        for name, found in positions.items()
        if len(found) > 1
    ]

    ragged = [
        {"line": line, "expected": len(header), "actual": len(fields)}
        for line, fields in rows
        if len(fields) != len(header)
    ]

    columns: list[dict] = []
    high_null: list[dict] = []
    drift: list[dict] = []
    for index, name in enumerate(header):
        cells = [
            (line, fields[index])
            for line, fields in rows
            if index < len(fields) and fields[index].strip()
        ]
        column, column_drift = _profile_column(name, index + 1, cells, len(rows))
        columns.append(column)
        drift.extend(column_drift)
        if rows and column["null_count"] / len(rows) >= high_null_threshold:
            high_null.append(
                {
                    "name": name,
                    "position": index + 1,
                    "null_rate": column["null_rate"],
                    "line": header_line,
                }
            )

    anomalies = {
        "duplicate_headers": duplicates,
        "ragged_rows": ragged,
        "high_null_columns": high_null,
        "type_drift": drift,
    }
    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": header_line,
        "row_count": len(rows),
        "column_count": len(header),
        "columns": columns,
        "anomalies": anomalies,
        "ok": not any(anomalies.values()),
    }
