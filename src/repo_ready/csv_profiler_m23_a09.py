"""Profile the dialect, schema and data quality of CSV text.

:func:`profile_csv` parses CSV text with :mod:`csv` and returns a plain dict of
JSON-serializable values.  The first non-blank record is the header; entirely
blank lines are skipped but still count towards line numbers.

Dialect
-------
The delimiter is one of :data:`DELIMITERS`: among those that split the header,
the one giving most records the header's width wins, then the widest header,
then :data:`DELIMITERS` order.  Fields are quoted with ``"``, or with ``'`` when
the text has no ``"`` and at least one field fully wrapped in ``'``.

Columns
-------
Cells are stripped of surrounding whitespace.  A cell is null when it is empty
or, ignoring case, one of :data:`NULL_TOKENS`; cells missing from a short row
are null too.  Each other cell is classified as the first matching type:

``int``
    Optional sign and digits without leading zeros (``007`` is a string).
``float``
    Finite decimal or exponent notation.
``bool``
    ``true`` or ``false``, ignoring case.
``iso_date``
    A valid ``YYYY-MM-DD`` calendar date.
``string``
    Anything else.

A column takes the type that a strict majority of its non-null cells share,
where ints widen to float if the column also has floats.  Without a majority,
or without any non-null cell, the column is ``string``.  ``distinct_count``
counts distinct non-null cell texts.  ``min`` and ``max`` cover the cells that
fit the column type; they are ``None`` when there are none.

Anomalies
---------
``ragged_rows``
    Rows whose cell count differs from the header's.  Extra cells are not
    profiled.
``duplicate_headers``
    Header names used by more than one column (case-sensitive).
``high_null_columns``
    Columns whose null rate reaches ``null_threshold``, with the null lines.
``type_drift``
    Non-null cells that do not fit the column type.  Every value fits a
    ``string`` column, so those never drift.

Line numbers and column positions are 1-based.  A record spanning several
lines is located by its first line.

Only the Python standard library is used; results are fully deterministic.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Iterator
from datetime import date
from typing import Any

__all__ = ["COLUMN_TYPES", "DELIMITERS", "NULL_TOKENS", "profile_csv"]

#: Column types, in classification order.
COLUMN_TYPES: tuple[str, ...] = ("int", "float", "bool", "iso_date", "string")

#: Delimiters considered by dialect detection, in order of preference.
DELIMITERS: tuple[str, ...] = (",", ";", "\t", "|")

#: Lower-case cell texts treated as null.
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})

_INT = re.compile(r"[+-]?(?:0|[1-9][0-9]*)")
_FLOAT = re.compile(r"[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_LINE_END = re.compile(r"\r\n|\n|\r")

_Record = tuple[int, list[str]]


def _convert(text: str, kind: str) -> Any:
    """Return ``text`` as a JSON-safe value of type ``kind``, or ``None``."""
    if kind == "int":
        if _INT.fullmatch(text):
            try:
                return int(text)
            except ValueError:  # longer than the interpreter's digit limit
                return None
    elif kind == "float":
        if _FLOAT.fullmatch(text):
            number = float(text)
            return number if math.isfinite(number) else None
    elif kind == "bool":
        return {"true": True, "false": False}.get(text.lower())
    elif kind == "iso_date":
        if _ISO_DATE.fullmatch(text):
            try:
                return date.fromisoformat(text).isoformat()
            except ValueError:
                return None
    else:
        return text
    return None


def _classify(text: str) -> str:
    return next(kind for kind in COLUMN_TYPES if _convert(text, kind) is not None)


def _records(text: str, delimiter: str, quotechar: str) -> Iterator[_Record]:
    """Yield ``(first line, stripped cells)`` for every non-blank record."""
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=delimiter,
        quotechar=quotechar,
        skipinitialspace=True,
    )
    start = 1
    for cells in reader:
        if cells:
            yield start, [cell.strip() for cell in cells]
        start = reader.line_num + 1


def _detect_quotechar(text: str, delimiters: tuple[str, ...]) -> str:
    if '"' in text:
        return '"'
    separators = re.escape("".join(delimiters)) + r"\r\n"
    quoted_field = rf"(?:\A|[{separators}]) *'(?:[^'\r\n]|'')*'(?=[{separators}]|\Z)"
    return "'" if re.search(quoted_field, text) else '"'


def _detect_delimiter(text: str, quotechar: str) -> str:
    best = DELIMITERS[0]
    best_score = (0.0, 0)
    for delimiter in DELIMITERS:
        try:
            widths = [len(cells) for _, cells in _records(text, delimiter, quotechar)]
        except csv.Error:
            continue
        if not widths or widths[0] < 2:
            continue
        score = (widths.count(widths[0]) / len(widths), widths[0])
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _detect_line_terminator(text: str) -> str | None:
    """Return the most common line ending, or ``None`` when there is none."""
    endings = _LINE_END.findall(text)
    if not endings:
        return None
    return max(("\n", "\r\n", "\r"), key=endings.count)


def _infer_type(type_counts: dict[str, int]) -> str:
    counts = dict(type_counts)
    if counts["float"]:
        counts["float"] += counts.pop("int")
    total = sum(counts.values())
    for kind, count in counts.items():
        if count * 2 > total:
            return kind
    return "string"


def _profile_column(
    position: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict[str, Any], list[int], list[dict[str, Any]]]:
    """Return the column's profile, its null lines and its drifting cells."""
    null_lines = [line for line, text in cells if text.lower() in NULL_TOKENS]
    present = [(line, text) for line, text in cells if text.lower() not in NULL_TOKENS]

    type_counts = dict.fromkeys(COLUMN_TYPES, 0)
    for _, text in present:
        type_counts[_classify(text)] += 1
    kind = _infer_type(type_counts)

    values = []
    drift = []
    for line, text in present:
        value = _convert(text, kind)
        if value is not None:
            values.append(value)
            continue
        drift.append(
            {
                "line": line,
                "column": position,
                "name": name,
                "expected": kind,
                "actual": _classify(text),
                "value": text,
            }
        )

    profile = {
        "position": position,
        "name": name,
        "type": kind,
        "type_counts": type_counts,
        "null_count": len(null_lines),
        "null_rate": round(len(null_lines) / len(cells), 6) if cells else 0.0,
        "distinct_count": len({text for _, text in present}),
        "min": min(values, default=None),
        "max": max(values, default=None),
    }
    return profile, null_lines, drift


def _duplicate_headers(line: int | None, header: list[str]) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    return [
        {"line": line, "name": name, "columns": columns}
        for name, columns in positions.items()
        if len(columns) > 1
    ]


def _check_arguments(text: object, delimiter: object, null_threshold: object) -> None:
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be a str or None, got {type(delimiter).__name__}")
        if len(delimiter) != 1 or delimiter in "\r\n \"'":
            raise ValueError(f"unsupported delimiter {delimiter!r}")
    if isinstance(null_threshold, bool) or not isinstance(null_threshold, (int, float)):
        raise TypeError(f"null_threshold must be a number, got {type(null_threshold).__name__}")
    if not 0 < null_threshold <= 1:
        raise ValueError(f"null_threshold must be in (0, 1], got {null_threshold}")


def profile_csv(
    text: str, *, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict[str, Any]:
    """Profile CSV ``text`` and report its data-quality anomalies.

    Args:
        text: The CSV document; a leading byte order mark is ignored.
        delimiter: Field delimiter to use instead of detecting one.
        null_threshold: Null rate in ``(0, 1]`` from which a column is
            reported as high-null.

    Returns:
        A dict with ``dialect``, ``header_line`` (``None`` for empty input),
        ``row_count`` (data rows), ``columns`` (in column order),
        ``anomalies`` (as described in the module docstring, ordered by line
        and then column; high-null columns by column) and ``ok`` (true when
        there are no anomalies).

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: An argument is out of range, or :mod:`csv` cannot parse
            the text.
    """
    _check_arguments(text, delimiter, null_threshold)
    text = text.removeprefix("\ufeff")

    quotechar = _detect_quotechar(text, DELIMITERS if delimiter is None else (delimiter,))
    if delimiter is None:
        delimiter = _detect_delimiter(text, quotechar)
    try:
        records = list(_records(text, delimiter, quotechar))
    except csv.Error as exc:
        raise ValueError(f"cannot parse CSV: {exc}") from exc

    header_line, header = records[0] if records else (None, [])
    rows = records[1:]

    columns = []
    high_null = []
    drift = []
    for index, name in enumerate(header):
        cells = [(line, row[index] if index < len(row) else "") for line, row in rows]
        profile, null_lines, column_drift = _profile_column(index + 1, name, cells)
        columns.append(profile)
        drift.extend(column_drift)
        if rows and len(null_lines) / len(rows) >= null_threshold:
            high_null.append(
                {
                    "column": index + 1,
                    "name": name,
                    "null_rate": profile["null_rate"],
                    "lines": null_lines,
                }
            )
    drift.sort(key=lambda item: (item["line"], item["column"]))

    anomalies = {
        "ragged_rows": [
            {"line": line, "expected": len(header), "actual": len(row)}
            for line, row in rows
            if len(row) != len(header)
        ],
        "duplicate_headers": _duplicate_headers(header_line, header),
        "high_null_columns": high_null,
        "type_drift": drift,
    }
    return {
        "dialect": {
            "delimiter": delimiter,
            "quotechar": quotechar,
            "line_terminator": _detect_line_terminator(text),
        },
        "header_line": header_line,
        "row_count": len(rows),
        "columns": columns,
        "anomalies": anomalies,
        "ok": not any(anomalies.values()),
    }
