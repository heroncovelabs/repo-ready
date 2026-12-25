"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

Dialect
-------
Unless a delimiter is given, each of ``,``, ``;``, tab and ``|`` is tried.  A
candidate must split the header into at least two fields; the one whose data
rows most often match the header width wins, then the one with the wider
header, then the earlier candidate.  ``,`` is used when no candidate
qualifies.  The quote character is always ``"``.

Rows
----
The first non-blank record is the header.  Blank lines are skipped, except in
a single-column file, where a blank line after the header is a null value.
Missing cells of a short row count as null; extra cells of a long row are
ignored.  Line numbers are 1-based physical lines on which a record starts.

Types
-----
Only the empty string is null, and values are never trimmed.  A value is an
``int`` (ASCII digits with an optional sign, at most 308 characters), a finite
``float``, a ``bool`` (``true`` or ``false`` in any case), an ``iso_date``
(a valid ``YYYY-MM-DD``) or else a ``string``.  A column gets the narrowest
type that fits every non-null value: ints mixed with floats make ``float``,
any other mixture makes ``string``, as does a column with no values.

Type drift
----------
The expected type of a column is its most frequent kind of value (ints and
floats count together as one numeric kind); ties go to the kind seen first.
Values of any other kind are drift, unless the expected type is ``string``.

Only the Python standard library is used; results are fully deterministic.
"""

from __future__ import annotations

import csv
import io
import math
import re
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "CsvProfileError", "profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")

_QUOTE = '"'
_MAX_INT_LENGTH = 308

_INT = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class CsvProfileError(ValueError):
    """Raised when :mod:`csv` cannot parse the text."""


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return every record, blank ones included, with its 1-based start line."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=_QUOTE)
    records = []
    start = 1
    try:
        for row in reader:
            records.append((start, row))
            start = reader.line_num + 1
    except csv.Error as exc:
        raise CsvProfileError(f"line {start}: {exc}") from exc
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter giving the most consistent table."""
    best = ","
    best_score = (-1.0, 0)
    for delimiter in CANDIDATE_DELIMITERS:
        try:
            rows = [row for _, row in _read_records(text, delimiter) if row]
        except CsvProfileError:
            continue
        if not rows or len(rows[0]) < 2:
            continue
        width = len(rows[0])
        data = rows[1:]
        consistency = sum(len(row) == width for row in data) / len(data) if data else 1.0
        if (consistency, width) > best_score:
            best, best_score = delimiter, (consistency, width)
    return best


def _classify(value: str) -> str:
    """Return the type name of one non-null value."""
    if _INT.fullmatch(value):
        return "int" if len(value) <= _MAX_INT_LENGTH else "string"
    if _FLOAT.fullmatch(value):
        return "float" if math.isfinite(float(value)) else "string"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _family(kind: str) -> str:
    return "numeric" if kind in ("int", "float") else kind


def _merge(kinds: set[str]) -> str:
    """Return the narrowest type covering every kind in ``kinds``."""
    if len(kinds) == 1:
        return next(iter(kinds))
    if kinds == {"int", "float"}:
        return "float"
    return "string"


def _bounds(column_type: str, values: list[str]) -> tuple:
    """Return the JSON-serializable ``(min, max)`` of the non-null ``values``."""
    if not values:
        return None, None
    if column_type == "int":
        typed = [int(value) for value in values]
    elif column_type == "float":
        typed = [float(value) for value in values]
    elif column_type == "bool":
        typed = [value.lower() == "true" for value in values]
    else:
        typed = values
    return min(typed), max(typed)


def _find_drift(name: str, index: int, cells: list[tuple[int, str, str]]) -> list[dict]:
    """Return drift entries for one column's ``(line, value, kind)`` cells."""
    counts: dict[str, int] = {}
    for _, _, kind in cells:
        counts[_family(kind)] = counts.get(_family(kind), 0) + 1
    if not counts:
        return []
    # ``max`` keeps the first of equal counts, i.e. the kind seen first.
    expected = max(counts, key=counts.__getitem__)
    if expected == "string":
        return []
    expected_type = _merge({kind for _, _, kind in cells if _family(kind) == expected})
    return [
        {
            "line": line,
            "column": name,
            "column_index": index,
            "expected_type": expected_type,
            "actual_type": kind,
            "value": value,
        }
        for line, value, kind in cells
        if _family(kind) != expected
    ]


def _duplicate_headers(header: list[str], line: int) -> list[dict]:
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    return [
        {"name": name, "line": line, "columns": columns}
        for name, columns in positions.items()
        if len(columns) > 1
    ]


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` whose first non-blank record is the header.

    Args:
        text: The CSV document.  Non-``str`` values raise ``TypeError``.
        delimiter: Field delimiter; detected when ``None``.  Other non-``str``
            values raise ``TypeError``; a string that is not one character, or
            is a quote or line break, raises ``ValueError``.
        high_null_threshold: A column is high-null when the file has data rows
            and its null rate is at least this.  Must be an ``int`` or
            ``float`` (``bool`` is rejected, else ``TypeError``) within
            ``[0, 1]`` (else ``ValueError``).

    Returns:
        A JSON-serializable dict with:

        - ``dialect``: ``delimiter`` and ``quotechar``;
        - ``row_count``: number of data rows, ragged ones included;
        - ``columns``: in column order, each with ``index`` (1-based),
          ``name``, ``type``, ``null_count``, ``null_rate``,
          ``distinct_count`` (distinct non-null raw values), ``min`` and
          ``max`` (``None`` without values; strings and dates compare as text);
        - ``ragged_rows``: ``line``, ``expected`` and ``actual`` widths, by line;
        - ``duplicate_headers``: ``name``, header ``line`` and 1-based
          ``columns``, by first occurrence;
        - ``high_null_columns``: ``index``, ``name`` and ``null_rate``, in
          column order;
        - ``type_drift``: ``line``, ``column``, ``column_index``,
          ``expected_type``, ``actual_type`` and ``value``, by column then line.

        Empty input yields zero rows and empty lists.

    Raises:
        CsvProfileError: :mod:`csv` cannot parse the text (for example a field
            exceeds its size limit).
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be a str, got {type(delimiter).__name__}")
        if len(delimiter) != 1 or delimiter in (_QUOTE, "\r", "\n"):
            raise ValueError(f"invalid delimiter: {delimiter!r}")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise TypeError(f"high_null_threshold must be a number, got {type(high_null_threshold).__name__}")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be within [0, 1], got {high_null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    header_at = next((position for position, (_, row) in enumerate(records) if row), None)
    header_line, header = records[header_at] if header_at is not None else (1, [])
    width = len(header)

    rows = []
    for line, row in records[header_at + 1 :] if header_at is not None else []:
        if row:
            rows.append((line, row))
        elif width == 1:
            rows.append((line, [""]))

    columns = []
    high_null = []
    drift = []
    for position, name in enumerate(header):
        index = position + 1
        cells = []
        for line, row in rows:
            value = row[position] if position < len(row) else ""
            if value:
                cells.append((line, value, _classify(value)))
        values = [value for _, value, _ in cells]
        column_type = _merge({kind for _, _, kind in cells})
        null_count = len(rows) - len(cells)
        null_rate = null_count / len(rows) if rows else 0.0
        minimum, maximum = _bounds(column_type, values)
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len(set(values)),
                "min": minimum,
                "max": maximum,
            }
        )
        if rows and null_rate >= high_null_threshold:
            high_null.append({"index": index, "name": name, "null_rate": null_rate})
        drift.extend(_find_drift(name, index, cells))

    return {
        "dialect": {"delimiter": delimiter, "quotechar": _QUOTE},
        "row_count": len(rows),
        "columns": columns,
        "ragged_rows": [
            {"line": line, "expected": width, "actual": len(row)} for line, row in rows if len(row) != width
        ],
        "duplicate_headers": _duplicate_headers(header, header_line),
        "high_null_columns": high_null,
        "type_drift": drift,
    }
