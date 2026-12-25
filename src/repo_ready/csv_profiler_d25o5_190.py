"""Profile CSV text: dialect, column schema and data-quality anomalies.

Dialect
-------
The quote character is always ``"``.  Unless a delimiter is given, it is chosen
from comma, semicolon, tab and pipe: among those that split the header into two
or more fields, the one with the most data records as wide as the header wins,
then the one with the wider header, then the earlier one in that list.  Comma is
used when none splits the header.  A candidate that cannot parse the text is
skipped.

Records
-------
The first record is the header.  Line numbers are 1-based physical lines, and a
record that spans several lines (quoted newlines) is reported at its first one.
A record whose width differs from the header's is *ragged*; it is reported and
left out of all column statistics.  A blank line is a record with no fields,
except under a one-column header, where it is a single empty value.

Types
-----
An empty field is null; nothing is trimmed, so whitespace is a value.  Values
are classified as ``bool`` (``true``/``false``, any case), ``int``, ``float``
(finite decimal or exponent notation), ``iso_date`` (a valid ``YYYY-MM-DD``) or
``string``.  A column takes the type of the strict majority of its non-null
values, counting ``int`` and ``float`` together as numbers (``float`` if any is
present).  Without a majority, or without values, it is ``string``.  A non-null
value that does not fit its column's type is a *type drift*.  Every value fits
``string``.

``min`` and ``max`` cover only the values that fit the column type (strings and
dates compare lexicographically) and are ``None`` when there are none.
``distinct_count`` counts distinct non-null field texts, including drifted ones.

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


def _read(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(first_line, fields)`` for every record in ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    line = 1
    try:
        for fields in reader:
            records.append((line, fields))
            line = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"malformed CSV at line {reader.line_num}: {exc}") from exc
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the delimiter as described in the module docstring."""
    best, best_score = ",", (-1, 0)
    for delimiter in DELIMITERS:
        try:
            records = _read(text, delimiter)
        except ValueError:
            # A wrong delimiter can merge a line into one oversized field.
            continue
        width = len(records[0][1]) if records else 0
        if width < 2:
            continue
        score = (sum(len(fields) == width for _, fields in records[1:]), width)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _classify(value: str) -> str:
    """Return the type name of one non-null field."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _FLOAT.fullmatch(value) and math.isfinite(float(value)):
        return "int" if _INT.fullmatch(value) else "float"
    if _DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(kinds: Counter) -> str:
    """Return the column type for a tally of non-null value types."""
    total = sum(kinds.values())
    if (kinds["int"] + kinds["float"]) * 2 > total:
        return "float" if kinds["float"] else "int"
    for kind in ("bool", "iso_date"):
        if kinds[kind] * 2 > total:
            return kind
    return "string"


def _fits(kind: str, column_type: str) -> bool:
    return column_type in ("string", kind) or (column_type == "float" and kind == "int")


def _convert(value: str, column_type: str):
    """Convert a conforming field to its JSON-serializable typed value."""
    if column_type == "int":
        # Leading zeros are dropped first so they cannot hit int()'s digit limit.
        magnitude = int(value.lstrip("+-").lstrip("0") or "0")
        return -magnitude if value.startswith("-") else magnitude
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile the CSV document held in ``text``.

    Args:
        text: CSV content whose first record is the header.
        delimiter: Field delimiter; detected when ``None``.  Must be a single
            character other than ``"``, carriage return or newline.
        null_threshold: A column is high-null when its null rate is strictly
            greater than this number, which must be between 0 and 1.

    Returns:
        A JSON-serializable dict with:

        - ``dialect``: ``delimiter`` and ``quotechar``.
        - ``row_count``: number of data records, ragged ones included.
        - ``columns``: in header order, dicts with ``name``, 1-based
          ``position``, ``type``, ``null_count``, ``null_rate`` (rounded to six
          places), ``distinct_count``, ``min`` and ``max``.
        - ``anomalies``: ``ragged_rows`` (``line``, ``expected_fields``,
          ``actual_fields``), ``duplicate_headers`` (``name``, ``positions``,
          ``line``), ``high_null_columns`` (``name``, ``position``,
          ``null_rate``, ``lines`` holding the nulls) and ``type_drift``
          (``line``, ``column``, ``position``, ``expected``, ``found``,
          ``value``).  Row entries are ordered by line then position; column
          entries by (first) position.

        Empty ``text`` yields no rows, columns or anomalies.

    Raises:
        TypeError: ``text``, ``delimiter`` or ``null_threshold`` has the wrong
            type.
        ValueError: ``delimiter`` or ``null_threshold`` is out of range, or
            :mod:`csv` cannot parse ``text``.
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
    records = _read(text, delimiter)
    header = records[0][1] if records else []
    width = len(header)

    rows: list[tuple[int, list[str]]] = []
    ragged = []
    for line, fields in records[1:]:
        if not fields and width == 1:
            fields = [""]
        if len(fields) == width:
            rows.append((line, fields))
        else:
            ragged.append({"line": line, "expected_fields": width, "actual_fields": len(fields)})

    columns = []
    high_null = []
    drift = []
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        position = index + 1
        positions.setdefault(name, []).append(position)
        null_lines = [line for line, fields in rows if not fields[index]]
        values = [(line, fields[index]) for line, fields in rows if fields[index]]
        kinds = [_classify(value) for _, value in values]
        column_type = _column_type(Counter(kinds))
        typed = []
        for (line, value), kind in zip(values, kinds):
            if _fits(kind, column_type):
                typed.append(_convert(value, column_type))
            else:
                drift.append(
                    {
                        "line": line,
                        "column": name,
                        "position": position,
                        "expected": column_type,
                        "found": kind,
                        "value": value,
                    }
                )
        ratio = len(null_lines) / len(rows) if rows else 0.0
        null_rate = round(ratio, 6)
        columns.append(
            {
                "name": name,
                "position": position,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in values}),
                "min": min(typed, default=None),
                "max": max(typed, default=None),
            }
        )
        if ratio > null_threshold:
            high_null.append(
                {"name": name, "position": position, "null_rate": null_rate, "lines": null_lines}
            )

    drift.sort(key=lambda item: (item["line"], item["position"]))
    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": len(records[1:]),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": [
                {"name": name, "positions": found, "line": 1}
                for name, found in positions.items()
                if len(found) > 1
            ],
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
