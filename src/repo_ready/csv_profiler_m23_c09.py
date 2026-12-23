"""Profile CSV text: dialect, column schema and data-quality anomalies.

The first record is the header.  Line numbers are 1-based physical lines of the
input, and a record spanning several lines (a quoted newline) is reported at the
line where it starts.

Dialect
-------
Fields are quoted with ``"``.  Unless a delimiter is given, it is the candidate
among comma, semicolon, tab and pipe that splits the header into the most
fields; ties go to the earlier candidate, so the fallback is a comma.

Values and types
----------------
A cell is null only when it is the empty string.  Values are not trimmed.
Each non-null value is one of:

``bool``
    ``true`` or ``false`` in any letter case.
``int``
    ASCII digits with an optional sign.
``float``
    A finite decimal number with a fraction and/or exponent.  ``nan`` and
    ``inf`` are strings.
``iso_date``
    A valid calendar date written ``YYYY-MM-DD``.
``string``
    Anything else.

A column whose values share one type has that type, and a mix of ``int`` and
``float`` is ``float``.  Any other mix, or a column with no values, is
``string``.  ``min`` and ``max`` follow the column type (strings compare by
code point) and are ``None`` when there are no values.  ``distinct_count``
counts distinct raw non-null strings.

Anomalies
---------
Ragged rows have a field count different from the header.  Their missing cells
count as null and their extra cells are ignored.  A blank line is a ragged row
with no fields, except in a one-column file, where it is a null value.

Type drift is judged against the dominant kind of a column (``int`` and
``float`` together form one numeric kind): the most frequent kind, with ties
going to the kind seen first.  Every value of another kind is a drift row.

A column is high-null when it has at least one null and its null rate is at
least ``high_null_threshold``.

Only the Python standard library is used; results are fully deterministic.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["profile_csv"]

_DELIMITERS = (",", ";", "\t", "|")
_QUOTECHAR = '"'
# CPython's default limit for converting between ``str`` and ``int``.
_MAX_INT_DIGITS = 4300

_INT = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _classify(value: str) -> tuple[str, object]:
    """Return the ``(type, parsed value)`` of a non-null cell."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool", lowered == "true"
    if _INT.fullmatch(value):
        if len(value.lstrip("+-")) <= _MAX_INT_DIGITS:
            return "int", int(value)
        return "string", value
    if _FLOAT.fullmatch(value):
        number = float(value)
        if math.isfinite(number):
            return "float", number
        return "string", value
    if _ISO_DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string", value
        return "iso_date", value
    return "string", value


def _kind(value_type: str) -> str:
    """Return the drift kind of a value type, merging the numeric types."""
    return "numeric" if value_type in ("int", "float") else value_type


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter that splits the header into most fields."""
    best, best_width = _DELIMITERS[0], 0
    for delimiter in _DELIMITERS:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
        try:
            width = len(next(reader, []))
        except csv.Error:
            # The main parse reports malformed input with its line number.
            continue
        if width > best_width:
            best, best_width = delimiter, width
    return best


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(starting line, fields)`` for every record in ``text``."""
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, quotechar=_QUOTECHAR
    )
    records = []
    line = 1
    try:
        for fields in reader:
            records.append((line, fields))
            line = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"malformed CSV at line {line}: {exc}") from exc
    return records


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict, list[int], list[dict]]:
    """Profile one column.

    Returns the column summary, the line numbers of its null cells and its
    type-drift rows.
    """
    null_lines = [line for line, value in cells if value == ""]
    values = [(line, value, *_classify(value)) for line, value in cells if value != ""]

    types = {value_type for _, _, value_type, _ in values}
    if len(types) == 1:
        column_type = next(iter(types))
    elif types == {"int", "float"}:
        column_type = "float"
    else:
        column_type = "string"

    if column_type == "string":
        comparable = [value for _, value, _, _ in values]
    else:
        comparable = [parsed for _, _, _, parsed in values]
    low = min(comparable, default=None)
    high = max(comparable, default=None)
    if column_type == "float":
        low, high = _as_float(low), _as_float(high)

    # Dicts keep insertion order, so ``max`` breaks ties by first appearance.
    counts: dict[str, int] = {}
    for _, _, value_type, _ in values:
        kind = _kind(value_type)
        counts[kind] = counts.get(kind, 0) + 1
    drift = []
    if len(counts) > 1:
        dominant = max(counts, key=counts.__getitem__)
        expected = dominant
        if dominant == "numeric":
            expected = "float" if "float" in types else "int"
        drift = [
            {
                "line": line,
                "column": index,
                "name": name,
                "expected_type": expected,
                "found_type": value_type,
                "value": value,
            }
            for line, value, value_type, _ in values
            if _kind(value_type) != dominant
        ]

    summary = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": len(null_lines) / len(cells) if cells else 0.0,
        "distinct_count": len({value for _, value, _, _ in values}),
        "min": low,
        "max": high,
    }
    return summary, null_lines, drift


def _as_float(number: int | float) -> int | float:
    """Convert a bound to ``float``, keeping integers too large to convert."""
    try:
        return float(number)
    except OverflowError:
        return number


def _duplicate_headers(header: list[str]) -> list[dict]:
    """Return repeated header names, ordered by their first column."""
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    return [
        {"line": 1, "name": name, "columns": columns}
        for name, columns in positions.items()
        if len(columns) > 1
    ]


def profile_csv(
    text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5
) -> dict:
    """Profile the CSV document in ``text``.

    Args:
        text: The whole CSV document; its first record is the header.
        delimiter: Field delimiter, or ``None`` to detect it from the header.
        high_null_threshold: Null rate from ``0`` to ``1`` at which a column
            with nulls is reported as high-null.

    Returns:
        A JSON-serializable dict with ``dialect``, ``row_count`` (data records),
        ``column_count``, ``columns`` and ``high_null_columns`` (in column
        order), ``duplicate_headers`` (by first column), ``ragged_rows`` (by
        line), ``type_drift_rows`` (by column, then line) and ``ok`` (true when
        all four anomaly lists are empty).  Column numbers are 1-based.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: ``delimiter`` is not a single usable character,
            ``high_null_threshold`` is outside ``[0, 1]``, or :mod:`csv`
            cannot parse ``text``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be a str, got {type(delimiter).__name__}")
        if len(delimiter) != 1 or delimiter in (_QUOTECHAR, "\r", "\n"):
            raise ValueError(f"invalid delimiter: {delimiter!r}")
    if isinstance(high_null_threshold, bool) or not isinstance(
        high_null_threshold, (int, float)
    ):
        raise TypeError(
            f"high_null_threshold must be a number, got {type(high_null_threshold).__name__}"
        )
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be in [0, 1], got {high_null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    header = records[0][1] if records else []
    width = len(header)

    rows = []
    ragged = []
    for line, fields in records[1:]:
        if not fields and width == 1:
            fields = [""]
        if len(fields) != width:
            ragged.append({"line": line, "expected": width, "actual": len(fields)})
        rows.append((line, fields))

    columns = []
    high_null = []
    drift = []
    for position, name in enumerate(header):
        cells = [
            (line, fields[position] if position < len(fields) else "")
            for line, fields in rows
        ]
        summary, null_lines, column_drift = _profile_column(position + 1, name, cells)
        columns.append(summary)
        drift.extend(column_drift)
        if null_lines and summary["null_rate"] >= high_null_threshold:
            high_null.append(
                {
                    "column": position + 1,
                    "name": name,
                    "null_rate": summary["null_rate"],
                    "lines": null_lines,
                }
            )

    duplicates = _duplicate_headers(header)
    return {
        "dialect": {"delimiter": delimiter, "quotechar": _QUOTECHAR},
        "row_count": len(rows),
        "column_count": width,
        "columns": columns,
        "duplicate_headers": duplicates,
        "ragged_rows": ragged,
        "high_null_columns": high_null,
        "type_drift_rows": drift,
        "ok": not (duplicates or ragged or high_null or drift),
    }
