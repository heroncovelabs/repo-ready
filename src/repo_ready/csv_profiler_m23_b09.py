"""Profile CSV text: dialect, column schema and data-quality anomalies.

The first record is the header.  Every line number is the 1-based physical
line on which a record *starts*, so quoted fields spanning several lines do
not shift later numbers.

Dialect
-------
The quote character is always ``"``.  When no delimiter is given, the one of
``,``, ``;``, tab and ``|`` that splits the header into the most fields is
used; ties go to the earliest in that list.

Types
-----
A null is an empty field; no other spelling is treated as null.  Values are
not trimmed.

``bool``
    ``true`` or ``false`` in any letter case.
``int``
    Optionally signed ASCII digits.
``float``
    Optionally signed ASCII decimal or exponent notation with a finite value.
``iso_date``
    A real calendar date written ``YYYY-MM-DD``.
``string``
    Anything else, including ``nan``, ``inf`` and numbers too large to hold.

A column has the type that fits all of its non-null values: a mix of ``int``
and ``float`` is ``float``, any other mix is ``string``, and a column with no
values is ``string``.

Type drift compares each value with the column's *dominant* type: the most
frequent of bool, numeric (``int`` and ``float`` together), ``iso_date`` and
``string``, ties going to the one seen first.  Values outside a non-string
dominant type are drift; a string-dominated column has none.

Ragged rows
-----------
A row whose field count differs from the header's is reported.  It still
counts as a row: missing cells are nulls and extra cells are ignored.  A blank
line is one empty field in a single-column file and zero fields otherwise.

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


def _classify(value: str) -> str:
    """Return the type name of one non-null field."""
    if value.lower() in ("true", "false"):
        return "bool"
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
    if _DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _group(kind: str) -> str:
    return "numeric" if kind in _NUMERIC else kind


def _column_type(kinds: set[str]) -> str:
    if len(kinds) == 1:
        return next(iter(kinds))
    if kinds == _NUMERIC:
        return "float"
    return "string"


def _convert(value: str, column_type: str) -> bool | int | float | str:
    """Convert a field to the JSON value used for column bounds."""
    if column_type == "bool":
        return value.lower() == "true"
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    return value


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every record in ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    line = 1
    try:
        for fields in reader:
            records.append((line, fields))
            line = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"malformed CSV at line {line}: {exc}") from exc
    if _ends_inside_quotes(text, delimiter):
        raise ValueError(f"malformed CSV at line {records[-1][0]}: unterminated quoted field")
    return records


def _ends_inside_quotes(text: str, delimiter: str) -> bool:
    """Tell whether ``text`` stops inside a quoted field.

    A marker line appended to the text is read back as a record of its own
    unless an open quoted field absorbs it.  ``strict=True`` is not used as it
    also rejects input that loses no rows, such as ``"a"b``.
    """
    marker = "x" if delimiter != "x" else "y"
    reader = csv.reader(io.StringIO(f"{text}\n{marker}", newline=""), delimiter=delimiter)
    last: list[str] = []
    try:
        for last in reader:
            pass
    except csv.Error:  # only the marker can push an open field over the size limit
        return True
    return last != [marker]


def _detect_delimiter(text: str) -> str:
    """Pick the candidate that splits the header record into the most fields."""

    def width(delimiter: str) -> int:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
        try:
            return len(next(reader, []))
        except csv.Error:
            return 0

    return max(DELIMITERS, key=width)


def _line_terminator(text: str, delimiter: str) -> str | None:
    """Return the line ending that closes the header record, if it has one."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    if next(reader, None) is None:
        return None
    last = io.StringIO(text, newline="").readlines()[reader.line_num - 1]
    for terminator in ("\r\n", "\n", "\r"):
        if last.endswith(terminator):
            return terminator
    return None


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict, list[int], list[dict]]:
    """Return the profile, null line numbers and type drift of one column."""
    null_lines = [line for line, value in cells if value == ""]
    typed = [(line, value, _classify(value)) for line, value in cells if value != ""]
    column_type = _column_type({kind for _, _, kind in typed})
    bounds = [_convert(value, column_type) for _, value, _ in typed]
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": len(null_lines) / len(cells) if cells else 0.0,
        "distinct_count": len({value for _, value, _ in typed}),
        "min": min(bounds, default=None),
        "max": max(bounds, default=None),
    }

    drift: list[dict] = []
    # Counter keeps first-seen order and max() returns the first of equal counts.
    counts = Counter(_group(kind) for _, _, kind in typed)
    dominant = max(counts, key=counts.__getitem__, default="string")
    if dominant != "string":
        expected = _column_type({kind for _, _, kind in typed if _group(kind) == dominant})
        drift = [
            {
                "line": line,
                "column": index,
                "name": name,
                "expected_type": expected,
                "actual_type": kind,
                "value": value,
            }
            for line, value, kind in typed
            if _group(kind) != dominant
        ]
    return profile, null_lines, drift


def profile_csv(
    text: str, *, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and report data-quality anomalies.

    Args:
        text: CSV content whose first record is the header.  Other types raise
            ``TypeError``.
        delimiter: Field delimiter, or ``None`` to detect it.  A non-string
            raises ``TypeError``; anything but one character other than ``"``,
            CR or LF raises ``ValueError``.
        null_threshold: A column is high-null when its null rate is strictly
            greater than this.  Non-numbers (and ``bool``) raise ``TypeError``;
            values outside ``0..1`` raise ``ValueError``.

    Returns:
        A JSON-serializable dict with ``dialect`` (``delimiter``,
        ``quotechar``, ``line_terminator``), ``row_count`` (data records),
        ``columns`` (in column order, each with 1-based ``index``, ``name``,
        ``type``, ``null_count``, ``null_rate``, ``distinct_count``, ``min``
        and ``max``), ``anomalies`` and ``ok`` (true when there are none).
        ``anomalies`` holds ``ragged_rows`` (by line), ``duplicate_headers``
        (by first column), ``high_null_columns`` (by column) and
        ``type_drift`` (by column, then line).

    Raises:
        ValueError: If the :mod:`csv` module cannot parse ``text``, or a quoted
            field is still open where the text ends.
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
    records = _read_records(text, delimiter)
    header_line, header = records[0] if records else (1, [])
    width = len(header)

    ragged = []
    rows = []
    for line, fields in records[1:]:
        if not fields and width == 1:
            fields = [""]
        if len(fields) != width:
            ragged.append({"line": line, "expected_fields": width, "actual_fields": len(fields)})
        rows.append((line, fields))

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    duplicates = [
        {"name": name, "line": header_line, "columns": columns}
        for name, columns in positions.items()
        if len(columns) > 1
    ]

    columns = []
    high_null = []
    drift = []
    for offset, name in enumerate(header):
        cells = [(line, fields[offset] if offset < len(fields) else "") for line, fields in rows]
        profile, null_lines, column_drift = _profile_column(offset + 1, name, cells)
        columns.append(profile)
        drift.extend(column_drift)
        if profile["null_rate"] > null_threshold:
            high_null.append(
                {
                    "column": offset + 1,
                    "name": name,
                    "null_rate": profile["null_rate"],
                    "lines": null_lines,
                }
            )

    return {
        "dialect": {
            "delimiter": delimiter,
            "quotechar": '"',
            "line_terminator": _line_terminator(text, delimiter),
        },
        "row_count": len(rows),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
        "ok": not (ragged or duplicates or high_null or drift),
    }
