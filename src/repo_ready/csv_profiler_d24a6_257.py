"""Profile CSV text: dialect, column schema and data-quality anomalies.

Pure standard library; all CSV parsing is done by :mod:`csv`.
:func:`profile_csv` takes CSV text and returns a plain ``dict`` that
``json.dumps`` accepts as is.  The same input always yields the same report.

Records and lines
    The first non-blank record is the header; every later non-blank record is
    a data row.  Line numbers are 1-based physical lines, and a record whose
    quoted fields span several lines is reported at the line it starts on.
    Blank lines are skipped but still counted, and listed in ``blank_lines``.

Dialect
    The delimiter is the candidate from :data:`DELIMITERS` that splits the
    header and gives the most rows the header's width (then the wider header,
    then :data:`DELIMITERS` order); ``,`` when none splits the header.  The
    quote character is always ``"``.

Values
    Cells are compared without surrounding whitespace.  Empty cells, the
    case-insensitive tokens in :data:`NULL_TOKENS` and cells missing from
    short rows are null.  Other cells are ``bool`` (``true``/``false``, any
    case), ``int``, ``float`` (finite, optional exponent), ``iso_date`` (a
    real ``YYYY-MM-DD`` calendar date) or ``string``.  Cells beyond the header
    width are reported as ragged but belong to no column.

Column types
    A column has the type shared by more than half of its non-null cells, and
    ``string`` when there is no such majority.  Ints and floats count together:
    the column is ``int`` when all its numbers are ints, else ``float``.  Each
    non-null cell of another type is a type drift; an int in a ``float``
    column is not.  ``min``/``max`` cover the cells that match the column type,
    or the text of every non-null cell for ``string`` columns.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterator
from datetime import date
from itertools import islice
from typing import Any

__all__ = [
    "COLUMN_TYPES",
    "DEFAULT_NULL_THRESHOLD",
    "DELIMITERS",
    "NULL_TOKENS",
    "profile_csv",
]

#: Types a column can be inferred as.
COLUMN_TYPES: tuple[str, ...] = ("int", "float", "bool", "iso_date", "string")

#: Candidate delimiters, in order of preference.
DELIMITERS: tuple[str, ...] = (",", "\t", ";", "|")

#: Case-folded cell texts treated as null.
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})

#: Null rate from which a column is reported as high-null.
DEFAULT_NULL_THRESHOLD = 0.5

#: Number of leading records examined to detect the delimiter.
_SAMPLE_RECORDS = 1000

# The digit bound keeps ints convertible to float and to JSON text.
_INT = re.compile(r"[+-]?[0-9]{1,300}")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_LINE_END = re.compile(r"\r\n|\n|\r")


def _records(text: str, delimiter: str, skip_space: bool) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(start_line, fields)`` per record; blank lines yield no fields."""
    lines = io.StringIO(text, newline="").readlines()
    reader = csv.reader(
        lines,
        delimiter=delimiter,
        quotechar='"',
        doublequote=True,
        skipinitialspace=skip_space,
    )
    start = 1
    try:
        for row in reader:
            if len(row) == 1 and not lines[start - 1].strip():
                row = []  # Only whitespace; a quoted empty cell is still a row.
            yield start, row
            start = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"malformed CSV record at line {start}: {exc}") from exc


def _skips_space(text: str, delimiter: str) -> bool:
    """Whether every header delimiter is followed by a space."""
    header = next((row for _, row in _records(text, delimiter, False) if row), [])
    return len(header) > 1 and all(name.startswith(" ") for name in header[1:])


def _detect_delimiter(text: str) -> str:
    best = DELIMITERS[0]
    best_score = (0, 1)
    for delimiter in DELIMITERS:
        try:
            records = _records(text, delimiter, _skips_space(text, delimiter))
            widths = [len(row) for _, row in islice(records, _SAMPLE_RECORDS) if row]
        except ValueError:
            continue
        if not widths or widths[0] < 2:
            continue
        score = (widths.count(widths[0]), widths[0])
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _parse_cell(text: str) -> tuple[str, Any]:
    """Return ``(type, value)`` for a stripped, non-null cell."""
    lowered = text.lower()
    if lowered in ("true", "false"):
        return "bool", lowered == "true"
    if _INT.fullmatch(text):
        return "int", int(text)
    if _FLOAT.fullmatch(text):
        number = float(text)
        if abs(number) != float("inf"):
            return "float", number
    if _DATE.fullmatch(text):
        try:
            return "iso_date", date.fromisoformat(text).isoformat()
        except ValueError:
            pass
    return "string", text


def _column_type(counts: dict[str, int]) -> str:
    total = sum(counts.values())
    numeric = counts["int"] + counts["float"]
    if numeric * 2 > total:
        return "float" if counts["float"] else "int"
    for kind in ("bool", "iso_date"):
        if counts[kind] * 2 > total:
            return kind
    return "string"


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _profile_column(
    index: int, name: str, rows: list[tuple[int, list[str]]]
) -> tuple[dict[str, Any], list[int], list[dict[str, Any]]]:
    """Return ``(profile, null_lines, drifts)`` for one column."""
    cells: list[tuple[int, str, str, Any]] = []
    null_lines: list[int] = []
    counts = dict.fromkeys(COLUMN_TYPES, 0)
    for line, row in rows:
        text = row[index].strip() if index < len(row) else ""
        if text.casefold() in NULL_TOKENS:
            null_lines.append(line)
            continue
        kind, value = _parse_cell(text)
        counts[kind] += 1
        cells.append((line, text, kind, value))

    column_type = _column_type(counts)
    values: list[Any]
    distinct: set[Any]
    if column_type == "string":
        values = [text for _, text, _, _ in cells]
        distinct = set(values)
    else:
        values = [value for _, _, kind, value in cells if _conforms(kind, column_type)]
        # Python has True == 1, so only numbers may share a key across types.
        distinct = {
            ("number" if kind in ("int", "float") else kind, value) for _, _, kind, value in cells
        }
    low = min(values) if values else None
    high = max(values) if values else None
    if column_type == "float":
        low, high = float(low), float(high)

    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "type_counts": counts,
        "null_count": len(null_lines),
        "null_rate": round(len(null_lines) / len(rows), 6) if rows else 0.0,
        "distinct_count": len(distinct),
        "min": low,
        "max": high,
    }
    drifts = [
        {
            "line": line,
            "index": index,
            "name": name,
            "expected": column_type,
            "actual": kind,
            "value": text,
        }
        for line, text, kind, _ in cells
        if not _conforms(kind, column_type)
    ]
    return profile, null_lines, drifts


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    Args:
        text: The CSV document; a leading byte order mark is ignored.
        delimiter: Field delimiter, or ``None`` to detect it.
        null_threshold: Columns whose null rate is at least this value, in
            ``(0, 1]``, are reported as high-null.

    Returns:
        A dict with these keys:

        - ``dialect``: ``delimiter``, ``quotechar``, ``doublequote``,
          ``skipinitialspace`` and ``lineterminator`` (the first one in the
          text, ``None`` when there is none);
        - ``header_line`` (``None`` for empty input), ``row_count`` and
          ``column_count``;
        - ``columns``: one profile per column in column order, with a 0-based
          ``index``;
        - ``ragged_rows``: rows ``short`` or ``long`` of the header, by line;
        - ``duplicate_headers``: repeated names with every column ``indexes``,
          by first occurrence;
        - ``high_null_columns``: by column, with the header ``line`` and the
          ``null_lines`` of the rows lacking a value;
        - ``type_drift_rows``: one entry per drifting cell, by line then column;
        - ``blank_lines``: skipped lines.

    Raises:
        TypeError: When ``text`` is not a string or ``delimiter`` is invalid.
        ValueError: When ``null_threshold`` is out of range or :mod:`csv`
            rejects the input.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    if not 0 < null_threshold <= 1:
        raise ValueError(f"null_threshold must be in (0, 1], got {null_threshold!r}")

    text = text.removeprefix("\ufeff")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    skip_space = _skips_space(text, delimiter)

    header_line: int | None = None
    names: list[str] = []
    rows: list[tuple[int, list[str]]] = []
    blank_lines: list[int] = []
    for line, row in _records(text, delimiter, skip_space):
        if not row:
            blank_lines.append(line)
        elif header_line is None:
            header_line = line
            names = [name.strip() for name in row]
        else:
            rows.append((line, row))

    ragged_rows = [
        {
            "line": line,
            "kind": "short" if len(row) < len(names) else "long",
            "expected_fields": len(names),
            "actual_fields": len(row),
        }
        for line, row in rows
        if len(row) != len(names)
    ]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"line": header_line, "name": name, "indexes": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    columns: list[dict[str, Any]] = []
    high_null_columns: list[dict[str, Any]] = []
    type_drift_rows: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        profile, null_lines, drifts = _profile_column(index, name, rows)
        columns.append(profile)
        type_drift_rows.extend(drifts)
        if rows and len(null_lines) / len(rows) >= null_threshold:
            high_null_columns.append(
                {
                    "line": header_line,
                    "index": index,
                    "name": name,
                    "null_rate": profile["null_rate"],
                    "null_lines": null_lines,
                }
            )
    type_drift_rows.sort(key=lambda drift: (drift["line"], drift["index"]))

    line_end = _LINE_END.search(text)
    return {
        "dialect": {
            "delimiter": delimiter,
            "quotechar": '"',
            "doublequote": True,
            "skipinitialspace": skip_space,
            "lineterminator": line_end.group() if line_end else None,
        },
        "header_line": header_line,
        "row_count": len(rows),
        "column_count": len(names),
        "columns": columns,
        "ragged_rows": ragged_rows,
        "duplicate_headers": duplicate_headers,
        "high_null_columns": high_null_columns,
        "type_drift_rows": type_drift_rows,
        "blank_lines": blank_lines,
    }
