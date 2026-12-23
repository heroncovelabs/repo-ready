"""Profile CSV text: column schema and data-quality anomalies.

The first record is the header.  Parsing uses :mod:`csv` in strict mode with a
double-quote quote character and a caller-supplied delimiter.

Values
------
A cell is null only when it is the empty string; nothing is stripped or
normalised.  Each non-null cell has one kind:

``int``
    ASCII digits with an optional sign.
``float``
    A decimal number with a fraction and/or exponent.
``bool``
    ``true`` or ``false`` in any letter case (``0`` and ``1`` are ``int``).
``iso_date``
    A real calendar date written ``YYYY-MM-DD``.
``string``
    Anything else, including ``nan``, ``inf`` and numbers too large to be
    represented finitely or longer than 4300 characters.

A column whose non-null cells share one kind has that type; a mix of ``int``
and ``float`` is ``float``; any other mix, or no non-null cell, is ``string``.

Anomalies
---------
Line numbers are 1-based physical lines of the input; a record spanning
several lines is reported at the line where it starts.

``duplicate_headers``
    Header names (compared exactly) used by more than one column.
``ragged_rows``
    Data rows whose field count differs from the header's.  Missing cells are
    profiled as null and extra cells are ignored.  A blank line is one empty
    field when there is a single column and zero fields otherwise.
``high_null_columns``
    Columns of a file with data rows whose null rate is at least
    ``high_null_threshold``.
``type_drift``
    Cells whose kind differs from the column's dominant (most frequent) kind,
    ties going to the kind seen first.  ``int`` and ``float`` count as the one
    kind ``float`` when a column holds both.

Only the Python standard library is used; results are fully deterministic.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["CSVProfileError", "profile_csv"]

_MAX_NUMBER_LENGTH = 4300
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class CSVProfileError(ValueError):
    """Raised when the text cannot be parsed as CSV."""


def _kind(value: str) -> str:
    """Return the kind of one non-null cell."""
    if len(value) <= _MAX_NUMBER_LENGTH and _FLOAT_RE.fullmatch(value):
        if not math.isfinite(float(value)):
            return "string"
        return "int" if _INT_RE.fullmatch(value) else "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _parse(value: str, column_type: str) -> int | float | bool | str:
    """Convert a non-null cell to the JSON value used for column bounds."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(starting line, fields)`` for every record in ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    records = []
    line = 1
    try:
        for fields in reader:
            records.append((line, fields))
            line = reader.line_num + 1
    except csv.Error as exc:
        raise CSVProfileError(f"malformed CSV in record starting at line {line}: {exc}") from exc
    return records


def _profile_column(
    position: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict, list[int], list[dict]]:
    """Profile one column from its ``(line, value)`` cells.

    Returns the column summary, the lines holding nulls and the drift entries.
    """
    null_lines = [line for line, value in cells if value == ""]
    present = [(line, value, _kind(value)) for line, value in cells if value != ""]

    kinds = [kind for _, _, kind in present]
    if {"int", "float"} <= set(kinds):
        kinds = ["float" if kind == "int" else kind for kind in kinds]
    # Counter keeps first-seen order among equal counts.
    counts = Counter(kinds)
    column_type = next(iter(counts)) if len(counts) == 1 else "string"

    drift = []
    if len(counts) > 1:
        expected = counts.most_common(1)[0][0]
        drift = [
            {
                "column": position,
                "name": name,
                "line": line,
                "value": value,
                "expected_type": expected,
                "actual_type": actual,
            }
            for (line, value, actual), family in zip(present, kinds)
            if family != expected
        ]

    parsed = [_parse(value, column_type) for _, value, _ in present]
    summary = {
        "column": position,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": len(null_lines) / len(cells) if cells else 0.0,
        "distinct_count": len({value for _, value, _ in present}),
        "min": min(parsed, default=None),
        "max": max(parsed, default=None),
    }
    return summary, null_lines, drift


def profile_csv(text: str, *, delimiter: str = ",", high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and report its schema and anomalies.

    Args:
        text: The whole CSV document; the first record is the header.
        delimiter: Single-character field separator, not a quote or newline.
        high_null_threshold: Null rate in ``[0, 1]`` at or above which a column
            is reported as high-null.

    Returns:
        A JSON-serializable dict with ``dialect``, ``row_count`` (data rows),
        ``column_count``, ``columns`` (in column order), ``anomalies`` (the
        four lists described in the module docstring, ordered by column and
        then line; ragged rows by line) and ``ok`` (true when there are no
        anomalies).  ``distinct_count`` counts distinct non-null cell texts.
        ``min`` and ``max`` follow the column type (strings and dates compare
        as text) and are ``None`` when every cell is null.  Empty ``text``
        yields no columns and no rows.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: ``delimiter`` or ``high_null_threshold`` is out of range.
        CSVProfileError: ``text`` is not well-formed CSV (a ``ValueError``).
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if not isinstance(delimiter, str):
        raise TypeError(f"delimiter must be a str, got {type(delimiter).__name__}")
    if len(delimiter) != 1 or delimiter in '"\r\n':
        raise ValueError(f"invalid delimiter: {delimiter!r}")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise TypeError(
            f"high_null_threshold must be a number, got {type(high_null_threshold).__name__}"
        )
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be within [0, 1], got {high_null_threshold}")

    records = _read_records(text, delimiter)
    header = (records[0][1] or [""]) if records else []
    width = len(header)

    ragged = []
    cells: list[list[tuple[int, str]]] = [[] for _ in header]
    for line, fields in records[1:]:
        if not fields and width == 1:
            fields = [""]
        if len(fields) != width:
            ragged.append({"line": line, "expected_fields": width, "actual_fields": len(fields)})
        for index, column_cells in enumerate(cells):
            column_cells.append((line, fields[index] if index < len(fields) else ""))

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    duplicates = [
        {"name": name, "columns": found, "line": 1}
        for name, found in positions.items()
        if len(found) > 1
    ]

    columns = []
    high_null = []
    drift = []
    for position, (name, column_cells) in enumerate(zip(header, cells), start=1):
        summary, null_lines, column_drift = _profile_column(position, name, column_cells)
        columns.append(summary)
        drift.extend(column_drift)
        if column_cells and summary["null_rate"] >= high_null_threshold:
            high_null.append(
                {
                    "column": position,
                    "name": name,
                    "null_rate": summary["null_rate"],
                    "lines": null_lines,
                }
            )

    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": max(len(records) - 1, 0),
        "column_count": width,
        "columns": columns,
        "anomalies": {
            "duplicate_headers": duplicates,
            "ragged_rows": ragged,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
        "ok": not (duplicates or ragged or high_null or drift),
    }
