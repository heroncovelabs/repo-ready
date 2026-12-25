"""Profile CSV text: dialect, column schema and data-quality anomalies.

Parsing
-------
The first non-blank record is the header.  Line numbers are 1-based physical
lines of the input; a record that spans several lines (a quoted field with
embedded newlines) is reported at the line where it starts.

Unless a delimiter is given, it is chosen from comma, semicolon, tab and pipe:
among those that split the header into two or more fields, the one with the
highest share of data rows matching the header width wins, then the widest
header, then the order listed.  A comma is used when none splits the header.

A data row whose field count differs from the header's is *ragged*.  Ragged
rows are reported and left out of column statistics and type-drift checks,
because their cells cannot be aligned reliably.  A blank line is a ragged row
with no fields, except in a one-column file where it is a null value.

Types
-----
A cell is null only when it is empty.  Non-null cells are classified, without
trimming, as ``bool`` (``true``/``false`` in any case), ``int``, ``float``
(finite decimal or exponent notation), ``iso_date`` (a valid ``YYYY-MM-DD``)
or ``string``.  A column whose cells share one type has that type; a mix of
``int`` and ``float`` is ``float``; any other mix, or no values at all, is
``string``.

``min`` and ``max`` are numbers for numeric columns, booleans for ``bool``
columns, and lexicographic string bounds for ``iso_date`` and ``string``
columns.  Both are ``None`` when a column has no values.

Type drift
----------
When more than half of a column's non-null cells share a type other than
``string`` (``int`` and ``float`` counting as one numeric type), every other
non-null cell in that column is reported as drift.

Only the Python standard library is used; results are fully deterministic.
"""

import csv
import io
import math
import re
from collections.abc import Iterator
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "CSVProfileError", "profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_NUMERIC = frozenset({"int", "float"})


class CSVProfileError(ValueError):
    """Raised when the :mod:`csv` module cannot parse the input."""


def _records(text: str, delimiter: str) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(starting_line, fields)`` for every record in ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    line = 1
    try:
        for fields in reader:
            yield line, fields
            line = reader.line_num + 1
    except csv.Error as exc:
        raise CSVProfileError(f"invalid CSV at line {line}: {exc}") from exc


def _split(text: str, delimiter: str) -> tuple[int | None, list[str], list[tuple[int, list[str]]]]:
    """Return ``(header_line, header, data_rows)`` for ``text``."""
    header_line = None
    header: list[str] = []
    rows: list[tuple[int, list[str]]] = []
    for line, fields in _records(text, delimiter):
        if header_line is None:
            if fields:
                header_line, header = line, fields
            continue
        if not fields and len(header) == 1:
            fields = [""]
        rows.append((line, fields))
    return header_line, header, rows


def _detect_delimiter(text: str) -> str:
    """Pick a delimiter as described in the module docstring."""
    best = CANDIDATE_DELIMITERS[0]
    best_score = (-1.0, 0)
    for delimiter in CANDIDATE_DELIMITERS:
        try:
            _, header, rows = _split(text, delimiter)
        except CSVProfileError:
            continue
        if len(header) < 2:
            continue
        matching = sum(len(fields) == len(header) for _, fields in rows)
        score = (matching / len(rows) if rows else 1.0, len(header))
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _classify(value: str) -> str:
    """Return the type name of one non-null cell."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        if not _INT_RE.fullmatch(value):
            return "float"
        try:
            int(value)
        except ValueError:  # exceeds the interpreter's integer digit limit
            return "string"
        return "int"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(kinds: set[str]) -> str:
    """Return the narrowest type holding every kind in ``kinds``."""
    if len(kinds) == 1:
        return next(iter(kinds))
    if kinds == _NUMERIC:
        return "float"
    return "string"


def _bounds(values: list[str], column_type: str) -> tuple[object, object]:
    """Return ``(min, max)`` of the non-null ``values`` of a column."""
    if not values:
        return None, None
    if column_type == "int":
        parsed: list = [int(value) for value in values]
    elif column_type == "float":
        parsed = [float(value) for value in values]
    elif column_type == "bool":
        parsed = [value.lower() == "true" for value in values]
    else:
        parsed = values
    return min(parsed), max(parsed)


def _dominant_type(kinds: list[str]) -> str | None:
    """Return the non-string type held by a strict majority of ``kinds``."""
    for family in (_NUMERIC, {"bool"}, {"iso_date"}):
        members = [kind for kind in kinds if kind in family]
        if 2 * len(members) > len(kinds):
            return _column_type(set(members))
    return None


def _duplicate_headers(header: list[str], line: int | None) -> list[dict]:
    """Return one entry per repeated header name, in first-column order."""
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    return [
        {"name": name, "column_indexes": indexes, "line": line}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]


def profile_csv(
    text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and report its schema and anomalies.

    Args:
        text: The CSV document.  Non-``str`` values raise ``TypeError``.
        delimiter: Field delimiter, or ``None`` to detect it.  Must be a
            single character other than a double quote, CR or LF.  Non-``str``
            values raise ``TypeError``; other invalid values raise
            ``ValueError``.
        high_null_threshold: A column is high-null when the data has rows and
            its null rate is at least this value.  Must be a number from 0 to
            1 (``bool`` is rejected): other types raise ``TypeError`` and
            values out of range raise ``ValueError``.

    Returns:
        A JSON-serializable dict with ``dialect``, ``header_line`` (``None``
        for empty input), ``column_count``, ``row_count`` (all data rows,
        ragged ones included), ``columns`` (in column order, each with 1-based
        ``index``, ``name``, ``type``, ``null_count``, ``null_rate`` rounded to
        six places, ``distinct_count`` of non-null cells, ``min`` and ``max``)
        and ``anomalies``: ``ragged_rows`` (by line), ``duplicate_headers`` and
        ``high_null_columns`` (by column) and ``type_drift`` (by column, then
        line).

    Raises:
        CSVProfileError: The :mod:`csv` module rejected the input, for example
            because a field exceeds its size limit.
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
    header_line, header, rows = _split(text, delimiter)

    aligned = []
    ragged = []
    for line, fields in rows:
        if len(fields) == len(header):
            aligned.append((line, fields))
        else:
            ragged.append(
                {"line": line, "expected_fields": len(header), "actual_fields": len(fields)}
            )

    columns = []
    high_null = []
    drift = []
    for position, name in enumerate(header):
        index = position + 1
        cells = [(line, fields[position]) for line, fields in aligned if fields[position] != ""]
        values = [value for _, value in cells]
        kinds = [_classify(value) for value in values]
        column_type = _column_type(set(kinds))
        null_count = len(aligned) - len(values)
        rate = null_count / len(aligned) if aligned else 0.0
        low, high = _bounds(values, column_type)
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": round(rate, 6),
                "distinct_count": len(set(values)),
                "min": low,
                "max": high,
            }
        )
        if aligned and rate >= high_null_threshold:
            high_null.append({"index": index, "name": name, "null_rate": round(rate, 6)})

        expected = _dominant_type(kinds)
        if expected is None:
            continue
        conforming = _NUMERIC if expected in _NUMERIC else {expected}
        for (line, value), actual in zip(cells, kinds):
            if actual not in conforming:
                drift.append(
                    {
                        "line": line,
                        "column_index": index,
                        "column": name,
                        "value": value,
                        "expected_type": expected,
                        "actual_type": actual,
                    }
                )

    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": header_line,
        "column_count": len(header),
        "row_count": len(rows),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": _duplicate_headers(header, header_line),
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
