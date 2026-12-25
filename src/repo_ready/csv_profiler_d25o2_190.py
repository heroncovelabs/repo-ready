"""Profile the dialect and schema of CSV text and detect data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
first non-blank record is the header; blank lines are skipped everywhere and
listed in ``blank_lines``.  Cell values and header names are compared with
surrounding whitespace removed.

Dialect
-------
The delimiter is the candidate from ``DELIMITERS`` that splits the header into
at least two fields and gives the most records the width of the header; ties
prefer the wider header, then the order of ``DELIMITERS``.  ``","`` is used
when no candidate splits the header.  The quote character is ``"`` unless the
text has none and holds fields wrapped in ``'``.

Types
-----
``int``
    Decimal digits with an optional sign.  Values with leading zeros, such as
    ``007``, are identifiers and therefore strings.
``float``
    Finite decimal numbers with a decimal point or an exponent.
``bool``
    ``true`` or ``false``, ignoring case.
``iso_date``
    Valid ``YYYY-MM-DD`` calendar dates.
``string``
    Everything else.

A column takes the type held by more than half of its non-null values, and is
``string`` when there is no such type or no value at all.  ``int`` and
``float`` values count together, as ``float`` if any of them is a float.
Values not conforming to the column type are type drift; every value conforms
to ``string``.  Bounds cover conforming values only: numbers, booleans, ISO
date strings, or strings in code point order.

Anomalies
---------
``ragged_rows``
    Records whose width differs from the header.  Cells missing from a short
    row count as null and cells beyond the header are not profiled.
``duplicate_headers``
    Names used by several columns, with the 0-based index of each.
``high_null_columns``
    Columns whose null rate is at least ``null_threshold``.
``type_drift``
    One entry per cell that does not conform to its column type.

Line numbers are 1-based physical lines.  A record spanning several lines,
because of quoted line breaks, is reported at the line where it starts.

Only the Python standard library is used; results are fully deterministic.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Iterable
from datetime import date

__all__ = ["DEFAULT_NULL_VALUES", "DELIMITERS", "TYPES", "profile_csv"]

# Column types in the order used by ``type_counts``.
TYPES = ("int", "float", "bool", "iso_date", "string")

# Delimiter candidates from most to least preferred.
DELIMITERS = (",", "\t", ";", "|")

# Values treated as null, ignoring case; the empty string is always null.
DEFAULT_NULL_VALUES = ("", "n/a", "na", "nan", "none", "null")

_LINE_TERMINATORS = ("\n", "\r\n", "\r")

# The digit limit keeps every accepted integer within the range of a float.
_INT = re.compile(r"[+-]?(?:0|[1-9][0-9]{0,299})")
_FLOAT = re.compile(r"[+-]?(?:(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")

# A record is its 1-based starting line and its fields.
_Record = tuple[int, list[str]]


def _classify(value: str) -> str:
    """Return the most specific type of a stripped, non-null ``value``."""
    if _INT.fullmatch(value):
        return "int"
    if _FLOAT.fullmatch(value):
        return "float" if math.isfinite(float(value)) else "string"
    if value.lower() in ("true", "false"):
        return "bool"
    if _ISO_DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, column_type: str) -> int | float | bool | str:
    """Convert a conforming ``value`` to a comparable, JSON-serializable one."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _column_type(counts: dict[str, int]) -> str:
    """Return the type held by a strict majority of the counted values."""
    total = sum(counts.values())
    shares = {
        "float" if counts["float"] else "int": counts["int"] + counts["float"],
        "bool": counts["bool"],
        "iso_date": counts["iso_date"],
    }
    for name, count in shares.items():
        if count * 2 > total:
            return name
    return "string"


def _conforms(value_type: str, column_type: str) -> bool:
    return column_type in ("string", value_type) or (column_type == "float" and value_type == "int")


def _parse(text: str, delimiter: str, quotechar: str) -> list[_Record]:
    """Return every record of ``text``, including blank ones."""
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=delimiter,
        quotechar=quotechar,
        skipinitialspace=delimiter != " ",
    )
    records = []
    start = 1
    try:
        for fields in reader:
            records.append((start, fields))
            start = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"invalid CSV record at line {start}: {exc}") from exc
    return records


def _detect_quotechar(text: str, delimiters: Iterable[str]) -> str:
    if '"' in text:
        return '"'
    separators = re.escape("".join(delimiters))
    quoted = rf"(?:^|[{separators}]) *'(?:[^'\r\n]|'')*'(?=[{separators}\r]|$)"
    return "'" if re.search(quoted, text, re.MULTILINE) else '"'


def _detect_delimiter(text: str, quotechar: str) -> str:
    best = DELIMITERS[0]
    best_score = (0, 0)
    for delimiter in DELIMITERS:
        try:
            widths = [len(fields) for _, fields in _parse(text, delimiter, quotechar) if fields]
        except ValueError:
            continue
        if not widths or widths[0] < 2:
            continue
        score = (widths.count(widths[0]), widths[0])
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _detect_line_terminator(text: str) -> str | None:
    """Return the most common line terminator, or ``None`` when there is none."""
    crlf = text.count("\r\n")
    counts = {"\n": text.count("\n") - crlf, "\r\n": crlf, "\r": text.count("\r") - crlf}
    best = max(_LINE_TERMINATORS, key=counts.__getitem__)
    return best if counts[best] else None


def _profile_column(
    index: int, name: str, rows: list[_Record], nulls: frozenset[str]
) -> tuple[dict, float, list[dict]]:
    """Return the profile of a column, its exact null rate and its type drift."""
    cells = []
    for line, fields in rows:
        value = fields[index].strip() if index < len(fields) else ""
        if value.lower() not in nulls:
            cells.append((line, value, _classify(value)))

    counts = dict.fromkeys(TYPES, 0)
    for _, _, value_type in cells:
        counts[value_type] += 1
    column_type = _column_type(counts)

    conforming = []
    drift = []
    for line, value, value_type in cells:
        if _conforms(value_type, column_type):
            conforming.append(_convert(value, column_type))
        else:
            drift.append(
                {
                    "line": line,
                    "index": index,
                    "column": name,
                    "value": value,
                    "expected": column_type,
                    "actual": value_type,
                }
            )

    null_count = len(rows) - len(cells)
    null_rate = null_count / len(rows) if rows else 0.0
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "type_counts": counts,
        "null_count": null_count,
        "null_rate": round(null_rate, 6),
        "distinct_count": len(set(conforming)) + len({entry["value"] for entry in drift}),
        "min": min(conforming, default=None),
        "max": max(conforming, default=None),
    }
    return profile, null_rate, drift


def _duplicate_headers(names: list[str], line: int) -> list[dict]:
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    return [{"line": line, "name": name, "indexes": indexes} for name, indexes in positions.items() if len(indexes) > 1]


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
    null_values: Iterable[str] = DEFAULT_NULL_VALUES,
) -> dict:
    """Profile CSV ``text`` and report its data-quality anomalies.

    Args:
        text: The CSV document; a leading byte order mark is ignored.
        delimiter: Field delimiter, detected from the text when ``None``.
        null_threshold: Null rate, above 0 and at most 1, from which a column
            is reported as high-null.
        null_values: Values treated as null, ignoring case, in addition to the
            empty string.

    Returns:
        A JSON-serializable dict with ``dialect`` (``delimiter``,
        ``quotechar`` and ``line_terminator``), ``header_line`` (``None`` for
        empty input), ``row_count`` (data rows), ``column_count``,
        ``blank_lines``, ``columns`` (profiles in column order), ``anomalies``
        (see the module docstring; rows are sorted by line, then column) and
        ``ok`` (true when there is no anomaly).  Null rates are rounded to six
        decimals.  Distinct counts cover non-null values, compared as the
        column type (``true`` equals ``TRUE``) or as text when they drift.

    Raises:
        TypeError: When an argument has the wrong type.
        ValueError: When ``delimiter`` or ``null_threshold`` is out of range,
            or :mod:`csv` cannot parse the text.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be a str, got {type(delimiter).__name__}")
        if len(delimiter) != 1 or delimiter in "\"'\r\n":
            raise ValueError(f"delimiter must be one character other than a quote or line break, got {delimiter!r}")
    if isinstance(null_threshold, bool) or not isinstance(null_threshold, (int, float)):
        raise TypeError(f"null_threshold must be a number, got {type(null_threshold).__name__}")
    if not 0 < null_threshold <= 1:
        raise ValueError(f"null_threshold must be above 0 and at most 1, got {null_threshold}")
    if isinstance(null_values, str):
        raise TypeError("null_values must be an iterable of strings, not a str")
    null_values = list(null_values)
    if not all(isinstance(value, str) for value in null_values):
        raise TypeError("null_values must contain only strings")
    nulls = frozenset({"", *(value.strip().lower() for value in null_values)})

    text = text.removeprefix("\ufeff")
    quotechar = _detect_quotechar(text, DELIMITERS if delimiter is None else (delimiter,))
    if delimiter is None:
        delimiter = _detect_delimiter(text, quotechar)

    records = _parse(text, delimiter, quotechar)
    blank_lines = [line for line, fields in records if not fields]
    rows = [record for record in records if record[1]]
    header_line = None
    names: list[str] = []
    if rows:
        header_line, header = rows.pop(0)
        names = [name.strip() for name in header]

    columns = []
    high_null = []
    drift = []
    for index, name in enumerate(names):
        profile, null_rate, column_drift = _profile_column(index, name, rows, nulls)
        columns.append(profile)
        drift.extend(column_drift)
        if null_rate >= null_threshold:
            high_null.append({"index": index, "column": name, "null_rate": profile["null_rate"]})
    drift.sort(key=lambda entry: (entry["line"], entry["index"]))

    anomalies = {
        "ragged_rows": [
            {"line": line, "expected": len(names), "actual": len(fields)}
            for line, fields in rows
            if len(fields) != len(names)
        ],
        "duplicate_headers": _duplicate_headers(names, header_line) if header_line is not None else [],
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
        "column_count": len(names),
        "blank_lines": blank_lines,
        "columns": columns,
        "anomalies": anomalies,
        "ok": not any(anomalies.values()),
    }
