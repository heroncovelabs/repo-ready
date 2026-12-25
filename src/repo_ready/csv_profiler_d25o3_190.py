"""Profile CSV text: dialect, column schema and data-quality anomalies.

Dialect
-------
The quote character is always ``"``.  Unless a delimiter is given, it is chosen
from ``,``, ``;``, tab and ``|``: a candidate must split the header into more
than one field, then the one with the most data rows matching the header width
wins, then the widest header, then the earliest candidate.  ``,`` is used when
no candidate splits the header.  Candidates that :mod:`csv` cannot parse are
skipped.

Records
-------
The first non-blank record is the header.  Line numbers are 1-based physical
lines of the input; a record spanning several lines is reported at its first
line.  A data row whose field count differs from the header's is *ragged*: its
missing cells count as null and its extra cells are ignored.  A blank line
after the header is a null value in a one-column file and otherwise a ragged
row with no fields.

Types
-----
Only the empty string is null; values are never trimmed.  Each value is one of
``int``, ``float`` (finite decimal or exponent notation), ``bool`` (``true`` or
``false`` in any case), ``iso_date`` (a real ``YYYY-MM-DD`` date) or
``string``.  A column's ``type`` fits all of its non-null values: ``int`` mixed
with ``float`` is ``float``, any other mix (or no values) is ``string``.

Type drift
----------
A column's ``dominant_type`` is its most frequent type, with ``int`` and
``float`` counted together and ties going to the type seen first.  Values of
another type are drift, unless the dominant type is ``string``, which accepts
any value.

``min`` and ``max`` follow the column ``type``: numeric for numbers,
chronological for dates, ``false < true`` for booleans and code point order for
strings.  They are ``None`` when a column has no values.

Only the Python standard library is used; results are fully deterministic.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["DELIMITERS", "profile_csv"]

DELIMITERS = (",", ";", "\t", "|")

_INT = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_NUMERIC = frozenset({"int", "float"})
# Longer integers exceed the interpreter's default str-to-int conversion limit.
_MAX_NUMBER_LENGTH = 4300


def _value_type(value: str) -> str:
    """Return the type name of one non-null cell."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    if len(value) <= _MAX_NUMBER_LENGTH and _FLOAT.fullmatch(value):
        if math.isfinite(float(value)):
            return "int" if _INT.fullmatch(value) else "float"
    return "string"


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(first_line, fields)`` for every record from the header on."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records: list[tuple[int, list[str]]] = []
    line = 1
    try:
        for fields in reader:
            if records or fields:
                records.append((line, fields))
            line = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"malformed CSV at line {reader.line_num}: {exc}") from exc
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the delimiter as described in the module docstring."""
    best, best_score = DELIMITERS[0], (0, 0)
    for delimiter in DELIMITERS:
        try:
            records = _records(text, delimiter)
        except ValueError:
            # A wrong delimiter can merge a long line into one oversized field.
            continue
        width = len(records[0][1]) if records else 0
        if width < 2:
            continue
        score = (sum(len(fields) == width for _, fields in records[1:]), width)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _bounds(column_type: str, values: list[str]) -> tuple:
    """Return JSON-serializable ``(min, max)`` for a column's non-null values."""
    if not values:
        return None, None
    if column_type == "int":
        typed: list = [int(value) for value in values]
    elif column_type == "float":
        typed = [float(value) for value in values]
    elif column_type == "bool":
        typed = [value.lower() == "true" for value in values]
    else:
        typed = values
    return min(typed), max(typed)


def _family(value_type: str) -> str:
    return "numeric" if value_type in _NUMERIC else value_type


def _profile_column(index: int, name: str, cells: list[tuple[int, str]]) -> tuple[dict, list[dict]]:
    """Return the column summary and its type-drift entries.

    ``cells`` holds ``(line, value)`` for every data row, in input order.
    """
    typed = [(line, value, _value_type(value)) for line, value in cells if value]
    kinds = {kind for _, _, kind in typed}
    if len(kinds) == 1:
        column_type = next(iter(kinds))
    elif kinds == _NUMERIC:
        column_type = "float"
    else:
        column_type = "string"

    # Insertion order makes ``max`` resolve ties in favour of the first seen.
    counts: dict[str, int] = {}
    for _, _, kind in typed:
        family = _family(kind)
        counts[family] = counts.get(family, 0) + 1
    dominant_family = max(counts, key=counts.__getitem__) if counts else None
    dominant = dominant_family
    if dominant_family == "numeric":
        dominant = "float" if "float" in kinds else "int"

    drift = []
    if dominant_family not in (None, "string"):
        drift = [
            {
                "line": line,
                "column": index,
                "name": name,
                "expected": dominant,
                "actual": kind,
                "value": value,
            }
            for line, value, kind in typed
            if _family(kind) != dominant_family
        ]

    values = [value for _, value, _ in typed]
    null_count = len(cells) - len(values)
    lower, upper = _bounds(column_type, values)
    summary = {
        "index": index,
        "name": name,
        "type": column_type,
        "dominant_type": dominant,
        "null_count": null_count,
        "null_rate": null_count / len(cells) if cells else 0.0,
        "distinct_count": len(set(values)),
        "min": lower,
        "max": upper,
    }
    return summary, drift


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and report data-quality anomalies.

    Args:
        text: CSV content, including its header row.
        delimiter: Field delimiter; detected when ``None``.  Must be a single
            character other than ``"``, carriage return or newline.
        high_null_threshold: A column is high-null when the file has data rows
            and its null rate is at least this value, from ``0`` to ``1``.

    Returns:
        A JSON-serializable dict with ``dialect`` (``delimiter``,
        ``quotechar``), ``row_count`` (data rows, ragged ones included),
        ``column_count``, ``columns`` (in column order), ``anomalies`` and
        ``ok`` (true when there are no anomalies).  ``anomalies`` holds
        ``ragged_rows`` (by line), ``duplicate_headers`` (by first column),
        ``high_null_columns`` (by column) and ``type_drift`` (by column, then
        line).  Column positions are 1-based.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If an argument is out of range or :mod:`csv` cannot parse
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
        raise ValueError(f"high_null_threshold must be from 0 to 1, got {high_null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _records(text, delimiter)
    header_line, header = records[0] if records else (1, [])
    width = len(header)

    ragged = []
    rows: list[tuple[int, list[str]]] = []
    for line, fields in records[1:]:
        if not fields and width == 1:
            fields = [""]
        if len(fields) != width:
            ragged.append({"line": line, "expected": width, "actual": len(fields)})
        rows.append((line, fields))

    columns = []
    drift: list[dict] = []
    positions: dict[str, list[int]] = {}
    for offset, name in enumerate(header):
        cells = [(line, fields[offset] if offset < len(fields) else "") for line, fields in rows]
        summary, column_drift = _profile_column(offset + 1, name, cells)
        columns.append(summary)
        drift.extend(column_drift)
        positions.setdefault(name, []).append(offset + 1)

    anomalies = {
        "ragged_rows": ragged,
        "duplicate_headers": [
            {"name": name, "columns": found, "line": header_line}
            for name, found in positions.items()
            if len(found) > 1
        ],
        "high_null_columns": [
            {"column": column["index"], "name": column["name"], "null_rate": column["null_rate"]}
            for column in columns
            if rows and column["null_rate"] >= high_null_threshold
        ],
        "type_drift": drift,
    }
    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": len(rows),
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
        "ok": not any(anomalies.values()),
    }
