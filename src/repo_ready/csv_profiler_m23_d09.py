"""Profile the dialect, schema and data quality of CSV text.

The first non-blank record is the header.  Blank lines are skipped, as
:class:`csv.DictReader` does.  Every line number is the 1-based physical line on
which a record *starts*, so quoted fields spanning several lines are counted.

Dialect
-------
Unless a delimiter is given, it is chosen from comma, semicolon, tab and pipe:
among those splitting the header into two or more fields, the one giving the
largest share of records as wide as the header wins, then the wider header, then
the order above.  Comma is the fallback.  The quote character is ``"``.

Types
-----
A null is an empty field (or one missing from a short row); values are never
trimmed.  Each other value is one of ``int``, ``float`` (finite decimal or
exponent notation), ``bool`` (``true``/``false``, any case), ``iso_date``
(a valid ``YYYY-MM-DD``) or ``string``.  A column takes the type held by a
strict majority of its non-null values, with ``int`` and ``float`` counted
together as numeric (``float`` if any value is a float).  Without a majority,
or without any value, the column is ``string``.

Anomalies
---------
``ragged_rows``
    Records whose field count differs from the header's.  Extra fields are
    ignored by the column statistics; missing fields count as null.
``duplicate_headers``
    Header names used more than once (exact comparison).
``high_null_columns``
    Columns whose null rate is strictly greater than ``null_threshold``.
``type_drift_rows``
    Non-null values that do not match their column's type.  They are excluded
    from that column's ``min`` and ``max``.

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
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_NUMERIC = frozenset({"int", "float"})


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record.

    Raises ``ValueError`` when :mod:`csv` cannot parse the text.
    """
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    start = 1
    try:
        for fields in reader:
            if fields:
                records.append((start, fields))
            start = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"invalid CSV at line {start}: {exc}") from exc
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the delimiter as described in the module docstring."""
    best = DELIMITERS[0]
    best_score = (0.0, 0)
    for delimiter in DELIMITERS:
        try:
            records = _records(text, delimiter)
        except ValueError:
            continue
        if not records or len(records[0][1]) < 2:
            continue
        width = len(records[0][1])
        matching = sum(len(fields) == width for _, fields in records)
        score = (matching / len(records), width)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _classify(value: str) -> str:
    """Return the type name of one non-null field."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    if _FLOAT.fullmatch(value) and math.isfinite(float(value)):
        if not _INT.fullmatch(value):
            return "float"
        try:
            int(value)
        except ValueError:  # beyond the interpreter's integer digit limit
            return "string"
        return "int"
    return "string"


def _column_type(kinds: list[str]) -> str:
    """Return the strict-majority type of a column's non-null value kinds."""
    groups = Counter("numeric" if kind in _NUMERIC else kind for kind in kinds)
    for group, count in groups.items():
        if count * 2 > len(kinds):
            if group == "numeric":
                return "float" if "float" in kinds else "int"
            return group
    return "string"


def _matches(kind: str, column_type: str) -> bool:
    return column_type in ("string", kind) or (column_type == "float" and kind == "int")


def _convert(value: str, column_type: str) -> int | float | bool | str:
    """Convert a conforming field to its JSON value for bound comparison."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and report its data-quality anomalies.

    Args:
        text: The CSV document.  Non-``str`` values raise ``TypeError``; text
            that :mod:`csv` cannot parse raises ``ValueError``.
        delimiter: Field delimiter, or ``None`` to detect it.  Must be a
            single character other than ``"``, CR or LF (``TypeError`` for a
            non-string, ``ValueError`` otherwise).
        null_threshold: A number from ``0`` to ``1``; columns with a higher
            null rate are reported.  Other types (including ``bool``) raise
            ``TypeError``; values out of range raise ``ValueError``.

    Returns:
        A JSON-serializable dict with ``dialect``, ``row_count`` (data records),
        ``columns`` (in header order, with 1-based ``index``) and ``anomalies``
        (see the module docstring).  Row anomalies are ordered by line, then
        column.  Text without any record yields no columns and no anomalies.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be a str, got {type(delimiter).__name__}")
        if len(delimiter) != 1 or delimiter in '"\r\n':
            raise ValueError(f"invalid delimiter: {delimiter!r}")
    if isinstance(null_threshold, bool) or not isinstance(null_threshold, (int, float)):
        raise TypeError(f"null_threshold must be a number, got {type(null_threshold).__name__}")
    if not 0 <= null_threshold <= 1:
        raise ValueError(f"null_threshold must be between 0 and 1, got {null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _records(text, delimiter)
    header_line, header = records[0] if records else (1, [])
    rows = records[1:]

    ragged = [
        {"line": line, "expected": len(header), "actual": len(fields)}
        for line, fields in rows
        if len(fields) != len(header)
    ]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    duplicates = [
        {"name": name, "line": header_line, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    columns = []
    high_null = []
    drift = []
    for offset, name in enumerate(header):
        index = offset + 1
        values = [
            (line, fields[offset])
            for line, fields in rows
            if offset < len(fields) and fields[offset] != ""
        ]
        kinds = [_classify(value) for _, value in values]
        column_type = _column_type(kinds)

        conforming = []
        for (line, value), kind in zip(values, kinds):
            if _matches(kind, column_type):
                conforming.append(_convert(value, column_type))
            else:
                drift.append(
                    {
                        "line": line,
                        "index": index,
                        "column": name,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )

        null_count = len(rows) - len(values)
        null_rate = null_count / len(rows) if rows else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in values}),
                "min": min(conforming, default=None),
                "max": max(conforming, default=None),
            }
        )
        if null_rate > null_threshold:
            high_null.append(
                {"index": index, "name": name, "line": header_line, "null_rate": null_rate}
            )

    drift.sort(key=lambda item: (item["line"], item["index"]))
    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": len(rows),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift_rows": drift,
        },
    }
