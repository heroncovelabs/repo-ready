"""Profile CSV text: dialect, column schema and data-quality anomalies.

Parsing uses the standard library :mod:`csv` module only.  The first non-blank
record is the header; every later record is a data row.  Line numbers are
1-based physical lines, and a record spanning several lines (a quoted field
with embedded newlines) is reported at the line where it starts.

Dialect
    The quote character is ``"``.  Unless given, the delimiter is whichever of
    ``,`` ``;`` tab and ``|`` splits the header into the most fields; ties go
    to the earlier one in that list.

Values
    Only the empty string is null.  Values are never stripped.  A non-null
    value is ``int`` (ASCII digits with an optional sign), ``float`` (finite
    decimal or exponent notation), ``bool`` (``true``/``false`` in any case),
    ``iso_date`` (a valid ``YYYY-MM-DD`` calendar date) or ``string``.

Column types
    A column has a specific type when every non-null value fits it; ``int``
    values also fit ``float``.  Mixed or all-null columns are ``string``.

Anomalies
    ``ragged_rows``
        Rows whose field count differs from the header's.  Missing cells count
        as null and extra cells are ignored.  A blank line in a multi-column
        file is ragged (zero fields) but is left out of ``row_count`` and the
        column statistics; in a single-column file it is a null value.
    ``duplicate_headers``
        Header names (compared exactly) used by more than one column.
    ``high_null_columns``
        Columns whose null rate is at least ``high_null_threshold`` and that
        have at least one data row.
    ``type_drift``
        Values that do not fit their column's majority type (``int`` and
        ``float`` are counted together; ties go to the type seen first).  A
        column whose majority type is ``string`` has no drift.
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


def _kind(value: str) -> str:
    """Return the narrowest type name of a non-null ``value``."""
    if _FLOAT.fullmatch(value):
        if not math.isfinite(float(value)):
            return "string"
        if not _INT.fullmatch(value):
            return "float"
        try:
            int(value)
        except ValueError:  # exceeds the interpreter's integer digit limit
            return "string"
        return "int"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _records(text: str, delimiter: str):
    """Yield ``(start_line, fields)`` for every CSV record in ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    start = 1
    try:
        for fields in reader:
            yield start, fields
            start = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"malformed CSV at line {reader.line_num}: {exc}") from exc


def _detect_delimiter(text: str) -> str:
    """Return the candidate that splits the header into the most fields."""

    def width(delimiter: str) -> int:
        return next((len(fields) for _, fields in _records(text, delimiter) if fields), 0)

    # ``max`` keeps the first of equal candidates.
    return max(DELIMITERS, key=width)


def _majority_type(kinds: list[str]) -> str:
    """Return the dominant type of ``kinds``, given in row order."""
    counts: dict[str, int] = {}
    for kind in kinds:
        family = "float" if kind == "int" else kind
        counts[family] = counts.get(family, 0) + 1
    # Insertion order makes ``max`` prefer the family seen first.
    family = max(counts, key=counts.__getitem__)
    if family == "float" and "float" not in kinds:
        return "int"
    return family


def _fits(kind: str, column_type: str) -> bool:
    return column_type in (kind, "string") or (kind == "int" and column_type == "float")


def _column_type(kinds: list[str]) -> str:
    """Return the type that every one of ``kinds`` fits, else ``string``."""
    found = set(kinds)
    if found == {"int", "float"}:
        return "float"
    return found.pop() if len(found) == 1 else "string"


def _bounds(values: list[str], column_type: str) -> tuple:
    """Return the JSON-serializable ``(min, max)`` of non-null ``values``."""
    if not values:
        return None, None
    if column_type == "int":
        converted = [int(value) for value in values]
    elif column_type == "float":
        converted = [float(value) for value in values]
    elif column_type == "bool":
        converted = [value.lower() == "true" for value in values]
    else:  # ISO dates order correctly as text
        converted = values
    return min(converted), max(converted)


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile the CSV document ``text``.

    Args:
        text: CSV content, header first.  Raises ``TypeError`` if not a ``str``.
        delimiter: Field delimiter, or ``None`` to detect it.  A non-string
            raises ``TypeError``; anything but one character other than a
            quote or line break raises ``ValueError``.
        high_null_threshold: Null rate from ``0`` to ``1`` at which a column is
            flagged.  Non-numbers (including ``bool``) raise ``TypeError`` and
            values outside the range raise ``ValueError``.

    Returns:
        A JSON-serializable dict with ``dialect``, ``row_count``,
        ``column_count``, ``columns`` (in column order), ``anomalies`` and
        ``ok`` (true when there are no anomalies).  Empty input yields no
        columns and no anomalies.

    Raises:
        ValueError: Also raised when :mod:`csv` cannot parse ``text``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be a str, got {type(delimiter).__name__}")
        if len(delimiter) != 1 or delimiter in '"\r\n':
            raise ValueError(f"invalid delimiter: {delimiter!r}")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise TypeError(f"high_null_threshold must be a number, got {type(high_null_threshold).__name__}")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be between 0 and 1, got {high_null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)

    header: list[str] = []
    header_line = 0
    rows: list[tuple[int, list[str]]] = []
    ragged: list[dict] = []
    for line, fields in _records(text, delimiter):
        if not header:
            header, header_line = fields, line
            continue
        if not fields and len(header) == 1:
            fields = [""]
        if len(fields) != len(header):
            ragged.append({"line": line, "expected_fields": len(header), "actual_fields": len(fields)})
        if fields:
            rows.append((line, fields))

    columns: list[dict] = []
    high_null: list[dict] = []
    drift: list[dict] = []
    positions: dict[str, list[int]] = {}
    for offset, name in enumerate(header):
        index = offset + 1
        positions.setdefault(name, []).append(index)
        cells = [(line, fields[offset] if offset < len(fields) else "") for line, fields in rows]
        null_lines = [line for line, value in cells if not value]
        present = [(line, value, _kind(value)) for line, value in cells if value]
        values = [value for _, value, _ in present]
        kinds = [kind for _, _, kind in present]
        column_type = _column_type(kinds)
        minimum, maximum = _bounds(values, column_type)
        rate = len(null_lines) / len(rows) if rows else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": round(rate, 6),
                "distinct_count": len(set(values)),
                "min": minimum,
                "max": maximum,
            }
        )
        if rows and rate >= high_null_threshold:
            high_null.append({"index": index, "name": name, "null_rate": round(rate, 6), "null_lines": null_lines})
        if kinds:
            expected = _majority_type(kinds)
            drift.extend(
                {
                    "line": line,
                    "index": index,
                    "name": name,
                    "expected_type": expected,
                    "actual_type": kind,
                    "value": value,
                }
                for line, value, kind in present
                if not _fits(kind, expected)
            )

    duplicates = [
        {"name": name, "line": header_line, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]
    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": len(rows),
        "column_count": len(header),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
        "ok": not (ragged or duplicates or high_null or drift),
    }
