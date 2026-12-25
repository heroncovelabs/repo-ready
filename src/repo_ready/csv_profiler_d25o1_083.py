"""Profile CSV text: dialect, column schema and data-quality anomalies.

Parsing
-------
The text is read with :mod:`csv` using ``"`` as the quote character.  Unless a
delimiter is given, it is chosen from ``,``, ``;``, tab and ``|``: among those
that split the header into two or more fields, the one with the largest share
of data rows matching the header width wins, then the wider header, then the
order listed.  A comma is used when no candidate qualifies.

Quoting is strict: an unterminated quoted field, or text between a closing
quote and the next delimiter, raises ``ValueError`` naming the line where the
record starts.

The first non-blank record is the header.  A blank line after it is a null
value in a one-column file and a ragged row with zero fields otherwise.  In a
ragged row, missing fields count as null and extra fields are ignored.  Line
numbers are 1-based physical lines; a record spanning several lines is
reported at the line where it starts.

Types
-----
An empty field is null; values are never trimmed.  Each other value is
``int``, ``float`` (finite decimal or exponent notation), ``bool`` (``true``
or ``false`` in any case), ``iso_date`` (a real ``YYYY-MM-DD`` date) or
``string``.  A column's ``type`` is the type that holds all of its values:
``int`` mixed with ``float`` is ``float``, any other mix is ``string``, and a
column without values is ``string``.

``min`` and ``max`` are numbers for numeric columns, booleans for ``bool``
columns, strings otherwise (compared by code point) and ``None`` for a column
without values.

Type drift
----------
A column's dominant type is its most frequent value type (``int`` counts as
``float`` when the column has any ``float``); a tie goes to the type seen
first.  When the dominant type is not ``string``, every value of another type
is reported as drift.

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
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_LINE_BREAK = re.compile(r"\r\n|\r|\n")


def _parse(value: str) -> tuple[str, object]:
    """Return the type of a non-null ``value`` and its comparable form."""
    if value.lower() in ("true", "false"):
        return "bool", value.lower() == "true"
    if _ISO_DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string", value
        return "iso_date", value
    if _FLOAT.fullmatch(value) and math.isfinite(float(value)):
        if not _INT.fullmatch(value):
            return "float", float(value)
        try:
            return "int", int(value)
        except ValueError:  # exceeds the interpreter's integer digit limit
            return "string", value
    return "string", value


def _read_records(text: str, delimiter: str, *, strict: bool) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every record from the header on."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=strict)
    records: list[tuple[int, list[str]]] = []
    start = 1
    try:
        for fields in reader:
            if fields or records:
                records.append((start, fields))
            start = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"malformed CSV at line {start}: {exc}") from exc
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the delimiter as described in the module docstring."""
    best = ","
    best_score = (-1.0, 0)
    for delimiter in DELIMITERS:
        try:
            # Lenient, so a malformed quote cannot disqualify the real delimiter
            # and let another one accept the text; the final read is strict.
            records = _read_records(text, delimiter, strict=False)
        except ValueError:
            continue
        width = len(records[0][1]) if records else 0
        if width < 2:
            continue
        rows = records[1:]
        matching = sum(len(fields) == width for _, fields in rows)
        score = (matching / len(rows) if rows else 0.0, width)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _column_type(kinds: set[str]) -> str:
    if len(kinds) == 1:
        return next(iter(kinds))
    if kinds == {"int", "float"}:
        return "float"
    return "string"


def _drift(cells: list[tuple[int, str, str]]) -> tuple[str, list[tuple[int, str, str]]]:
    """Return the dominant type of ``(line, kind, value)`` cells and the outliers."""
    has_float = any(kind == "float" for _, kind, _ in cells)

    def family(kind: str) -> str:
        return "float" if kind == "int" and has_float else kind

    # Counter preserves first-seen order, so max() breaks ties by appearance.
    counts = Counter(family(kind) for _, kind, _ in cells)
    if not counts:
        return "string", []
    dominant = max(counts, key=counts.__getitem__)
    if dominant == "string":
        return dominant, []
    return dominant, [cell for cell in cells if family(cell[1]) != dominant]


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and report data-quality anomalies.

    Args:
        text: CSV document whose first non-blank record is the header.
        delimiter: Single-character field delimiter, or ``None`` to detect it.
        high_null_threshold: A column is high-null when the file has data rows
            and its null rate is at least this value, from ``0`` to ``1``.

    Returns:
        A JSON-serializable dict with ``dialect`` (``delimiter``,
        ``quotechar`` and ``line_terminator``, the first line break or
        ``None``), ``row_count``, ``column_count``, ``columns`` (in header
        order), ``anomalies`` and ``ok`` (true when there are no anomalies).
        ``anomalies`` holds ``ragged_rows`` (by line), ``duplicate_headers``
        (by first column), ``high_null_columns`` (by column) and
        ``type_drift`` (by column, then line).  Column numbers are 1-based and
        ``null_rate`` is rounded to six places.  Text with no records yields
        no columns.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: ``delimiter`` or ``high_null_threshold`` is out of range,
            or :mod:`csv` cannot parse ``text``.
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
    records = _read_records(text, delimiter, strict=True)
    header_line, header = records[0] if records else (1, [])
    width = len(header)
    rows = [(line, fields if fields or width != 1 else [""]) for line, fields in records[1:]]

    ragged = [
        {"line": line, "expected_fields": width, "actual_fields": len(fields)}
        for line, fields in rows
        if len(fields) != width
    ]

    positions: dict[str, list[int]] = {}
    for number, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(number)
    duplicates = [
        {"name": name, "line": header_line, "columns": numbers}
        for name, numbers in positions.items()
        if len(numbers) > 1
    ]

    columns: list[dict] = []
    high_null: list[dict] = []
    type_drift: list[dict] = []
    for index, name in enumerate(header):
        number = index + 1
        null_lines: list[int] = []
        cells: list[tuple[int, str, str]] = []
        parsed: list[object] = []
        for line, fields in rows:
            value = fields[index] if index < len(fields) else ""
            if value == "":
                null_lines.append(line)
                continue
            kind, comparable = _parse(value)
            cells.append((line, kind, value))
            parsed.append(comparable)

        column_type = _column_type({kind for _, kind, _ in cells})
        if column_type == "float":
            parsed = [float(item) for item in parsed]
        elif column_type == "string":
            parsed = [value for _, _, value in cells]
        null_rate = len(null_lines) / len(rows) if rows else 0.0
        columns.append(
            {
                "index": number,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": round(null_rate, 6),
                "distinct_count": len({value for _, _, value in cells}),
                "min": min(parsed, default=None),
                "max": max(parsed, default=None),
            }
        )
        if rows and null_rate >= high_null_threshold:
            high_null.append(
                {
                    "column": number,
                    "name": name,
                    "null_rate": round(null_rate, 6),
                    "lines": null_lines,
                }
            )
        expected, outliers = _drift(cells)
        type_drift.extend(
            {
                "line": line,
                "column": number,
                "name": name,
                "expected_type": expected,
                "actual_type": kind,
                "value": value,
            }
            for line, kind, value in outliers
        )

    line_break = _LINE_BREAK.search(text)
    return {
        "dialect": {
            "delimiter": delimiter,
            "quotechar": '"',
            "line_terminator": line_break.group() if line_break else None,
        },
        "row_count": len(rows),
        "column_count": width,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": type_drift,
        },
        "ok": not (ragged or duplicates or high_null or type_drift),
    }
