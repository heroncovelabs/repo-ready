"""Profile CSV text: dialect, column schema and data-quality anomalies.

Parsing
-------
Only :mod:`csv` is used.  The first non-blank record is the header and every
later non-blank record is a data row; blank lines are skipped, as
:class:`csv.DictReader` does.  Line numbers are 1-based physical lines of the
input, and a record spanning several lines is reported at its first line.

When no delimiter is given, ``,``, ``;``, tab and ``|`` are tried.  Among those
that split the header into two or more fields, the one with the most data rows
as wide as the header wins, then the widest header, then the order listed.
``,`` is used when none qualifies.

Values
------
A null is an empty field.  Values are not trimmed.  Non-null values are:

``int``
    ASCII digits with an optional sign.
``float``
    A finite decimal number with a fraction and/or exponent.
``bool``
    ``true`` or ``false`` in any case.
``iso_date``
    A valid calendar date written ``YYYY-MM-DD``.
``string``
    Anything else, including ``nan``, ``inf`` and numbers too large for a float.

Column types
------------
A column takes a non-string type when more than half of its non-null values
have it.  ``int`` and ``float`` count together as numbers, and the column is
``float`` if any of them is a float.  Otherwise, and for all-null columns, the
type is ``string``.  Non-null values that do not fit the column type are
``type_drift``; they are left out of ``min`` and ``max``.

Ragged rows still contribute to column statistics: missing cells are nulls and
extra cells are ignored.  ``distinct_count`` counts distinct non-null texts.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["profile_csv"]

_DELIMITERS = (",", ";", "\t", "|")
_INT = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _value_type(value: str) -> str:
    """Return the type name of one non-null field."""
    if _FLOAT.fullmatch(value):
        if not math.isfinite(float(value)):
            return "string"
        if not _INT.fullmatch(value):
            return "float"
        # The length guard keeps int() within Python's digit limit.
        return "int" if len(value) <= 4300 else "string"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(starting line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    start = 1
    try:
        for row in reader:
            if row:
                records.append((start, row))
            start = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"invalid CSV at line {start}: {exc}") from exc
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the delimiter as described in the module docstring."""
    best = ","
    best_score = (-1, 0)
    for candidate in _DELIMITERS:
        try:
            records = _records(text, candidate)
        except ValueError:
            continue
        if not records or len(records[0][1]) < 2:
            continue
        width = len(records[0][1])
        score = (sum(len(row) == width for _, row in records[1:]), width)
        if score > best_score:
            best, best_score = candidate, score
    return best


def _column_type(kinds: list[str]) -> str:
    """Infer a column type from the types of its non-null values."""
    half = len(kinds) / 2
    floats = kinds.count("float")
    if kinds.count("int") + floats > half:
        return "float" if floats else "int"
    for name in ("bool", "iso_date"):
        if kinds.count(name) > half:
            return name
    return "string"


def _fits(kind: str, column_type: str) -> bool:
    return column_type in ("string", kind) or (column_type == "float" and kind == "int")


def _convert(value: str, column_type: str):
    """Return ``value`` as the JSON-serializable object used for bounds."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and report its data-quality anomalies.

    Args:
        text: CSV document.  Empty or blank-only text gives an empty report.
        delimiter: Field delimiter, or ``None`` to detect it.  A non-string
            raises ``TypeError``; anything but one character other than a
            double quote, CR or LF raises ``ValueError``.
        high_null_threshold: A column is high-null when the table has data rows
            and its null rate is at least this value.  A non-number (or
            ``bool``) raises ``TypeError``; a value outside ``[0, 1]`` raises
            ``ValueError``.

    Returns:
        A JSON-serializable dict with ``dialect``, ``header_line`` (``None``
        for empty input), ``row_count``, ``columns`` (in column order) and
        ``anomalies``: ``ragged_rows`` (by line), ``duplicate_headers`` (by
        first column), ``high_null_columns`` (by column) and ``type_drift``
        (by line, then column).  Column numbers are 1-based and ``null_rate``
        is rounded to six places.

    Raises:
        TypeError: ``text`` or an option has the wrong type.
        ValueError: An option is out of range or :mod:`csv` cannot parse
            ``text``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be a str, got {type(delimiter).__name__}")
        if len(delimiter) != 1 or delimiter in '"\r\n':
            raise ValueError(f"invalid delimiter: {delimiter!r}")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise TypeError(
            f"high_null_threshold must be a number, got {type(high_null_threshold).__name__}"
        )
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be in [0, 1], got {high_null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _records(text, delimiter)
    header_line, header = records[0] if records else (None, [])
    rows = records[1:]

    ragged = [
        {"line": line, "expected": len(header), "actual": len(row)}
        for line, row in rows
        if len(row) != len(header)
    ]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    duplicates = [
        {"line": header_line, "name": name, "columns": columns}
        for name, columns in positions.items()
        if len(columns) > 1
    ]

    columns = []
    high_null = []
    drift = []
    for offset, name in enumerate(header):
        index = offset + 1
        cells = [(line, row[offset] if offset < len(row) else "") for line, row in rows]
        present = [(line, value, _value_type(value)) for line, value in cells if value != ""]
        column_type = _column_type([kind for _, _, kind in present])
        bounds = []
        for line, value, kind in present:
            if _fits(kind, column_type):
                bounds.append(_convert(value, column_type))
            else:
                drift.append(
                    {
                        "line": line,
                        "column": index,
                        "name": name,
                        "expected_type": column_type,
                        "actual_type": kind,
                        "value": value,
                    }
                )
        null_count = len(rows) - len(present)
        rate = null_count / len(rows) if rows else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": round(rate, 6),
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if rows and rate >= high_null_threshold:
            high_null.append(
                {"line": header_line, "column": index, "name": name, "null_rate": round(rate, 6)}
            )

    drift.sort(key=lambda item: (item["line"], item["column"]))
    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": header_line,
        "row_count": len(rows),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
