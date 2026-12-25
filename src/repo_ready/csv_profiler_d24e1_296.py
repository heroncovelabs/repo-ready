"""Profile CSV text: dialect, column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report.  The same text always yields the same
report.

Parsing
-------
The delimiter is the one of :data:`DELIMITERS` that splits the header and
gives the largest share of sampled records the header's width; ties go to the
wider header, then to :data:`DELIMITERS` order, and ``,`` is the fallback.
The quote character is ``"``, or ``'`` when the text has single-quoted fields
and no double quote at all.  A leading byte order mark is dropped.

The first non-blank record is the header.  Blank lines are skipped but still
count towards line numbers.  Every reported line is the 1-based physical line
on which the record starts, even when quoted fields span several lines.
Surrounding whitespace is removed from header names and values.

Columns
-------
Values that case-insensitively match :data:`NULL_TOKENS` are null, and so are
the cells missing from a short row.  Cells beyond the header are not profiled.
Other values are classified as:

``int``
    Decimal digits with an optional sign.  Numbers with leading zeros such as
    ``007`` are identifiers, hence strings.
``float``
    A finite decimal with a fraction and/or an exponent.
``bool``
    ``true`` or ``false``, in any case.
``iso_date``
    A real calendar date written ``YYYY-MM-DD``.
``string``
    Anything else.

A column takes the type shared by more than half of its non-null values, where
integers and floats count together and give ``float`` if any float is present.
Without such a majority, or without any values, it is a ``string`` column.
Distinct counts compare non-null value text.  Bounds cover only the values
that fit the column type; string bounds are lexicographic.

Anomalies
---------
``ragged_rows``
    Rows whose field count differs from the header's.
``duplicate_headers``
    Header names used by more than one column.
``high_null_columns``
    Columns whose null rate is at least ``null_threshold``.
``type_drift``
    Values that do not fit their column's type.  Every value fits a
    ``string`` column.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from collections.abc import Iterator
from datetime import date
from itertools import islice
from typing import Any

__all__ = ["COLUMN_TYPES", "DELIMITERS", "NULL_TOKENS", "profile_csv"]

COLUMN_TYPES: tuple[str, ...] = ("int", "float", "bool", "iso_date", "string")

#: Candidate delimiters, in order of preference.
DELIMITERS: tuple[str, ...] = (",", ";", "\t", "|")

#: Lower-case spellings of a missing value.
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})

_SAMPLE_RECORDS = 100
_RATE_DIGITS = 6

# Longer integers are left as strings: they fit neither a float nor, with
# Python's integer conversion limit, reliably into JSON.
_MAX_INT_DIGITS = 300

_INT = re.compile(r"[+-]?(?:0|[1-9][0-9]*)")
_FLOAT = re.compile(r"[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_SINGLE_QUOTED = re.compile(r"(?:\A|[,;\t|\r\n]) *'[^'\r\n]*' *(?=[,;\t|\r\n]|\Z)")
_LINE_TERMINATOR = re.compile(r"\r\n|\n|\r")


def _records(text: str, delimiter: str, quotechar: str) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(first line, stripped fields)`` for every non-blank record."""
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=delimiter,
        quotechar=quotechar,
        skipinitialspace=True,
    )
    line = 1
    for fields in reader:
        if fields:
            yield line, [field.strip() for field in fields]
        line = reader.line_num + 1


def _detect_quotechar(text: str) -> str:
    return "'" if '"' not in text and _SINGLE_QUOTED.search(text) else '"'


def _detect_delimiter(text: str, quotechar: str) -> str:
    best = DELIMITERS[0]
    best_score = (0.0, 0)
    for delimiter in DELIMITERS:
        try:
            sample = islice(_records(text, delimiter, quotechar), _SAMPLE_RECORDS)
            widths = [len(fields) for _, fields in sample]
        except csv.Error:
            continue
        if not widths or widths[0] < 2:
            continue
        score = (widths.count(widths[0]) / len(widths), widths[0])
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _parse(value: str) -> tuple[str, Any]:
    """Return the type name and the parsed form of a non-null value."""
    if _INT.fullmatch(value):
        if len(value) <= _MAX_INT_DIGITS:
            return "int", int(value)
        return "string", value
    if _FLOAT.fullmatch(value):
        number = float(value)
        return ("float", number) if math.isfinite(number) else ("string", value)
    if value.lower() in ("true", "false"):
        return "bool", value.lower() == "true"
    if _ISO_DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string", value
        return "iso_date", value
    return "string", value


def _column_type(counts: Counter[str]) -> str:
    """Return the majority type, falling back to ``string``."""
    total = sum(counts.values())
    if (counts["int"] + counts["float"]) * 2 > total:
        return "float" if counts["float"] else "int"
    for name in ("bool", "iso_date"):
        if counts[name] * 2 > total:
            return name
    return "string"


def _profile_column(
    position: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict[str, Any], list[int], list[dict[str, Any]]]:
    """Return the profile, the null lines and the type drift of one column."""
    null_lines = [line for line, value in cells if value.lower() in NULL_TOKENS]
    parsed = [
        (line, value, *_parse(value)) for line, value in cells if value.lower() not in NULL_TOKENS
    ]
    counts = Counter(kind for _, _, kind, _ in parsed)
    column_type = _column_type(counts)

    bounds: list[Any] = []
    drift: list[dict[str, Any]] = []
    for line, value, kind, typed in parsed:
        if column_type == "string":
            bounds.append(value)
        elif column_type == "float" and kind in ("int", "float"):
            bounds.append(float(typed))
        elif kind == column_type:
            bounds.append(typed)
        else:
            drift.append(
                {
                    "line": line,
                    "position": position,
                    "name": name,
                    "expected": column_type,
                    "actual": kind,
                    "value": value,
                }
            )

    profile = {
        "position": position,
        "name": name,
        "type": column_type,
        "type_counts": {kind: counts[kind] for kind in COLUMN_TYPES},
        "null_count": len(null_lines),
        "null_rate": round(len(null_lines) / len(cells), _RATE_DIGITS) if cells else 0.0,
        "distinct_count": len({value for _, value, _, _ in parsed}),
        "min": min(bounds, default=None),
        "max": max(bounds, default=None),
    }
    return profile, null_lines, drift


def _duplicate_headers(line: int | None, header: list[str]) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    return [
        {"line": line, "name": name, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]


def profile_csv(text: str, *, null_threshold: float = 0.5) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank record is a header.

    Args:
        text: The CSV document.  Other types raise ``TypeError``.
        null_threshold: Null rate from which a column is reported as
            high-null.  Must be a number (else ``TypeError``) greater than 0
            and at most 1 (else ``ValueError``).

    Returns:
        A JSON-serializable dict with:

        - ``dialect``: ``delimiter``, ``quotechar`` and ``line_terminator``
          (the first one in the text, ``None`` if there is none);
        - ``header_line``: line of the header, ``None`` for empty input;
        - ``row_count`` (data rows) and ``column_count``;
        - ``columns``: one profile per header column, in column order, with a
          1-based ``position``;
        - ``anomalies``: lists for the kinds in the module docstring.  Row
          anomalies are sorted by line then position, column anomalies by
          position;
        - ``ok``: true when there are no anomalies.

    Raises:
        csv.Error: The :mod:`csv` module cannot parse the text, for example
            because a field exceeds ``csv.field_size_limit()``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if isinstance(null_threshold, bool) or not isinstance(null_threshold, (int, float)):
        raise TypeError(f"null_threshold must be a number, got {type(null_threshold).__name__}")
    if not 0 < null_threshold <= 1:
        raise ValueError(f"null_threshold must be in (0, 1], got {null_threshold}")

    text = text.removeprefix("\ufeff")
    quotechar = _detect_quotechar(text)
    delimiter = _detect_delimiter(text, quotechar)
    terminator = _LINE_TERMINATOR.search(text)

    records = _records(text, delimiter, quotechar)
    header_line, header = next(records, (None, []))
    rows = list(records)
    width = len(header)

    ragged_rows = [
        {
            "line": line,
            "expected_fields": width,
            "actual_fields": len(fields),
        }
        for line, fields in rows
        if len(fields) != width
    ]

    columns: list[dict[str, Any]] = []
    high_null_columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [(line, fields[index] if index < len(fields) else "") for line, fields in rows]
        profile, null_lines, drift = _profile_column(index + 1, name, cells)
        columns.append(profile)
        type_drift.extend(drift)
        if rows and len(null_lines) / len(rows) >= null_threshold:
            high_null_columns.append(
                {
                    "line": header_line,
                    "position": index + 1,
                    "name": name,
                    "null_rate": profile["null_rate"],
                    "null_lines": null_lines,
                }
            )
    type_drift.sort(key=lambda item: (item["line"], item["position"]))

    anomalies = {
        "ragged_rows": ragged_rows,
        "duplicate_headers": _duplicate_headers(header_line, header),
        "high_null_columns": high_null_columns,
        "type_drift": type_drift,
    }
    return {
        "dialect": {
            "delimiter": delimiter,
            "quotechar": quotechar,
            "line_terminator": terminator.group() if terminator else None,
        },
        "header_line": header_line,
        "row_count": len(rows),
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
        "ok": not any(anomalies.values()),
    }
