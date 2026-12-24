"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

The first record is the header and every later record is a data row.  Line
numbers are 1-based physical lines; a record that spans several lines (because
of a quoted newline) is reported at the line where it starts.

Dialect
    Quoting always uses ``"``.  When no delimiter is given it is chosen from
    ``,``, ``;``, tab and ``|``: among those that split the header into two or
    more fields, the one giving the largest share of data rows the header's
    width wins, then the wider header, then the order listed.  If none splits
    the header, ``,`` is used.

Values
    Only the empty string (or a cell missing from a short row) is null.  Values
    are not stripped.  Each non-null value is classified as ``int`` (ASCII
    digits with an optional sign, at most 308 digits), ``float`` (finite
    decimal or exponent notation), ``bool`` (``true``/``false`` in any case),
    ``iso_date`` (a real ``YYYY-MM-DD`` date) or ``string``.

Columns
    ``type`` is the narrowest type that holds every non-null value: integers
    mixed with floats give ``float``, any other mixture gives ``string``, and
    a column with no values is ``string``.  ``dominant_type`` is the most
    frequent kind of value (integers and floats are counted together, as
    ``float`` if any float is present); ties go to the kind seen first.  It is
    ``None`` for a column with no values.

Anomalies
    A ragged row has a different number of fields from the header (a blank line
    has none).  Its cells still count towards the columns they line up with;
    missing cells are null and surplus cells are ignored.  A type-drift entry
    is a value that does not fit its column's ``dominant_type``; everything
    fits ``string``.

Only the Python standard library is used; results are fully deterministic.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["profile_csv"]

_DELIMITERS = (",", ";", "\t", "|")
_QUOTECHAR = '"'
_MAX_INT_DIGITS = 308
_INT_RE = re.compile(r"[+-]?([0-9]+)")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_NUMERIC = frozenset({"int", "float"})


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every record in ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=_QUOTECHAR)
    records = []
    start = 1
    try:
        for fields in reader:
            records.append((start, fields))
            start = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"invalid CSV at line {start}: {exc}") from exc
    return records


def _detect_delimiter(text: str) -> str:
    """Choose a delimiter as described in the module docstring."""
    best = ","
    best_score: tuple[float, int] | None = None
    for delimiter in _DELIMITERS:
        try:
            records = _read_records(text, delimiter)
        except ValueError:
            continue
        if not records or len(records[0][1]) < 2:
            continue
        width = len(records[0][1])
        rows = records[1:]
        matching = sum(len(fields) == width for _, fields in rows)
        score = (matching / len(rows) if rows else 1.0, width)
        if best_score is None or score > best_score:
            best, best_score = delimiter, score
    return best


def _classify(value: str) -> str:
    """Return the type name of one non-null cell."""
    integer = _INT_RE.fullmatch(value)
    if integer:
        return "int" if len(integer.group(1)) <= _MAX_INT_DIGITS else "string"
    if _FLOAT_RE.fullmatch(value):
        return "float" if math.isfinite(float(value)) else "string"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(kinds: set[str]) -> str:
    if len(kinds) == 1:
        return next(iter(kinds))
    if kinds == _NUMERIC:
        return "float"
    return "string"


def _dominant_type(kinds: list[str]) -> str | None:
    if not kinds:
        return None
    numeric = "float" if "float" in kinds else "int"
    # Counter keeps insertion order, so max() breaks ties by first appearance.
    counts = Counter(numeric if kind in _NUMERIC else kind for kind in kinds)
    return max(counts, key=counts.__getitem__)


def _fits(kind: str, expected: str) -> bool:
    return expected in ("string", kind) or (expected == "float" and kind == "int")


def _bounds(values: list[str], column_type: str) -> tuple:
    """Return ``(min, max)`` of the non-null ``values`` in their column type."""
    if not values:
        return None, None
    if column_type == "int":
        converted = [int(value) for value in values]
    elif column_type == "float":
        converted = [float(value) for value in values]
    elif column_type == "bool":
        converted = [value.lower() == "true" for value in values]
    else:
        # ISO dates order chronologically as text.
        converted = values
    return min(converted), max(converted)


def profile_csv(text, *, delimiter=None, high_null_threshold=0.5) -> dict:
    """Profile CSV ``text`` and report its schema and anomalies.

    Args:
        text: The CSV document as a ``str``; other types raise ``TypeError``.
        delimiter: A single character, or ``None`` to detect it.  Other types
            raise ``TypeError``; a string that is not one character, or is a
            quote or line break, raises ``ValueError``.
        high_null_threshold: A column is high-null when there is at least one
            data row and its null rate is greater than or equal to this.  Must
            be an ``int`` or ``float`` (``bool`` is rejected, ``TypeError``)
            between 0 and 1 (``ValueError``).

    Returns:
        A JSON-serializable dict with ``dialect`` (``delimiter``,
        ``quotechar``), ``row_count`` (data rows), ``column_count``,
        ``columns`` (in header order) and ``anomalies``.  Each column has
        ``position`` (1-based), ``name``, ``type``, ``dominant_type``,
        ``null_count``, ``null_rate`` (rounded to 6 places), ``distinct_count``
        (distinct non-null texts), ``min`` and ``max``.  ``anomalies`` holds
        ``ragged_rows`` (by line), ``duplicate_headers`` (by first position),
        ``high_null_columns`` (by position) and ``type_drift_rows`` (by line,
        then position).  Empty text gives zero rows and columns.

    Raises:
        ValueError: Also raised when :mod:`csv` cannot parse ``text``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be a str, got {type(delimiter).__name__}")
        if len(delimiter) != 1 or delimiter in (_QUOTECHAR, "\r", "\n"):
            raise ValueError(f"invalid delimiter: {delimiter!r}")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        kind = type(high_null_threshold).__name__
        raise TypeError(f"high_null_threshold must be a number, got {kind}")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be between 0 and 1, got {high_null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    header_line, header = records[0] if records else (1, [])
    rows = records[1:]

    ragged = [
        {"line": line, "expected_fields": len(header), "field_count": len(fields)}
        for line, fields in rows
        if len(fields) != len(header)
    ]

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    duplicates = [
        {"line": header_line, "name": name, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]

    columns = []
    high_null = []
    drift = []
    for index, name in enumerate(header):
        position = index + 1
        values = []
        lines = []
        null_lines = []
        for line, fields in rows:
            value = fields[index] if index < len(fields) else ""
            if value:
                values.append(value)
                lines.append(line)
            else:
                null_lines.append(line)

        kinds = [_classify(value) for value in values]
        column_type = _column_type(set(kinds))
        dominant = _dominant_type(kinds)
        lowest, highest = _bounds(values, column_type)
        null_fraction = len(null_lines) / len(rows) if rows else 0.0
        null_rate = round(null_fraction, 6)
        columns.append(
            {
                "position": position,
                "name": name,
                "type": column_type,
                "dominant_type": dominant,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len(set(values)),
                "min": lowest,
                "max": highest,
            }
        )
        if rows and null_fraction >= high_null_threshold:
            high_null.append(
                {"position": position, "name": name, "null_rate": null_rate, "lines": null_lines}
            )
        for line, value, kind in zip(lines, values, kinds):
            if not _fits(kind, dominant):
                drift.append(
                    {
                        "line": line,
                        "position": position,
                        "name": name,
                        "expected_type": dominant,
                        "actual_type": kind,
                        "value": value,
                    }
                )
    drift.sort(key=lambda entry: (entry["line"], entry["position"]))

    return {
        "dialect": {"delimiter": delimiter, "quotechar": _QUOTECHAR},
        "row_count": len(rows),
        "column_count": len(header),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift_rows": drift,
        },
    }
