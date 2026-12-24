"""Profile CSV text: dialect, column schema and data-quality anomalies.

The first non-blank record is the header; every later record is a data row.
Line numbers are 1-based physical lines of the input, and a record that spans
several lines (a quoted line break) is reported at the line where it starts.

Dialect
-------
When no delimiter is given, ``,``, ``;``, tab and ``|`` are tried.  A candidate
must split the header into at least two fields; the one whose data rows most
often match the header width wins, then the one with the wider header, then the
earlier candidate.  ``,`` is used when no candidate qualifies.

Values
------
Cells are never trimmed.  Only the empty string is null.  Each other cell is an
``int``, a ``float`` (finite decimal or exponent notation), a ``bool``
(``true``/``false`` in any case), an ``iso_date`` (a valid ``YYYY-MM-DD``) or a
``string``.  Numbers too large to represent as a finite float, or longer than
4300 characters, are strings.

Columns
-------
A column takes the type held by more than half of its non-null cells, counting
``int`` and ``float`` together (``float`` if any of them is a float).  Without
such a majority, or without any values, it is a ``string`` column.  Non-null
cells that do not fit the column type are type drift; everything fits
``string``.  ``min`` and ``max`` cover the cells that fit (strings and dates
compare lexicographically) and are ``None`` when there are none.
``distinct_count`` counts distinct non-null cell texts, drifted ones included.

Ragged rows (field count differs from the header) are reported and left out of
all column statistics.  A blank line is a ragged row with no fields, except in
a single-column file, where it is one null cell.

Only the Python standard library is used; results are fully deterministic.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")

_MAX_NUMBER_LENGTH = 4300
_INT = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_LINE_BREAK = re.compile(r"\r\n|\r|\n")


def _records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every record, header first.

    Blank lines before the header are dropped.  Raises ``ValueError`` when
    :mod:`csv` cannot parse the text.
    """
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar)
    records: list[tuple[int, list[str]]] = []
    start = 1
    try:
        for fields in reader:
            if records or fields:
                records.append((start, fields))
            start = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"invalid CSV at line {start}: {exc}") from exc
    return records


def _infer_delimiter(text: str, quotechar: str) -> str:
    """Pick the candidate delimiter that splits ``text`` most consistently."""
    best = ","
    best_score = (-1.0, 0)
    for delimiter in CANDIDATE_DELIMITERS:
        if delimiter == quotechar:
            continue
        try:
            records = _records(text, delimiter, quotechar)
        except ValueError:
            continue
        if not records or len(records[0][1]) < 2:
            continue
        width = len(records[0][1])
        widths = [len(fields) for _, fields in records[1:] if fields]
        share = widths.count(width) / len(widths) if widths else 1.0
        if (share, width) > best_score:
            best, best_score = delimiter, (share, width)
    return best


def _classify(cell: str) -> str:
    """Return the type name of one non-null cell."""
    if len(cell) <= _MAX_NUMBER_LENGTH and _FLOAT.fullmatch(cell):
        if not math.isfinite(float(cell)):
            return "string"
        return "int" if _INT.fullmatch(cell) else "float"
    if cell.lower() in ("true", "false"):
        return "bool"
    if _DATE.fullmatch(cell):
        try:
            date.fromisoformat(cell)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(kinds: list[str]) -> str:
    """Return the majority type of the non-null cell types ``kinds``."""
    half = len(kinds) / 2
    if kinds.count("int") + kinds.count("float") > half:
        return "float" if "float" in kinds else "int"
    for name in ("bool", "iso_date"):
        if kinds.count(name) > half:
            return name
    return "string"


def _fits(kind: str, column_type: str) -> bool:
    if column_type == "string" or kind == column_type:
        return True
    return column_type == "float" and kind == "int"


def _convert(cell: str, column_type: str) -> int | float | bool | str:
    """Convert a cell that fits ``column_type`` to its comparable JSON value."""
    if column_type == "int":
        return int(cell)
    if column_type == "float":
        return float(cell)
    if column_type == "bool":
        return cell.lower() == "true"
    return cell


def _profile_column(
    position: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict, list[dict]]:
    """Profile one column from its ``(line, cell)`` pairs.

    Returns the column summary and its type-drift entries in line order.
    """
    present = [(line, cell, _classify(cell)) for line, cell in cells if cell != ""]
    column_type = _column_type([kind for _, _, kind in present])
    values = []
    drift = []
    for line, cell, kind in present:
        if _fits(kind, column_type):
            values.append(_convert(cell, column_type))
        else:
            drift.append(
                {
                    "line": line,
                    "column": position,
                    "name": name,
                    "expected": column_type,
                    "actual": kind,
                    "value": cell,
                }
            )
    null_count = len(cells) - len(present)
    summary = {
        "position": position,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_count / len(cells) if cells else 0.0,
        "distinct_count": len({cell for _, cell, _ in present}),
        "min": min(values, default=None),
        "max": max(values, default=None),
    }
    return summary, drift


def _check_character(label: str, value: object) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, got {type(value).__name__}")
    if len(value) != 1 or value in "\r\n":
        raise ValueError(f"{label} must be a single non-newline character, got {value!r}")


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    quotechar: str = '"',
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and report its data-quality anomalies.

    Args:
        text: The CSV document.  It may be empty.
        delimiter: Field delimiter; inferred as described in the module
            docstring when ``None``.
        quotechar: Quote character.
        high_null_threshold: A column whose null rate is at or above this
            value (``0`` to ``1``) is high-null.  Columns of a file without
            any well-formed data row are never flagged.

    Returns:
        A JSON-serializable dict with ``dialect``, ``header_line`` (``None``
        for input without a header), ``row_count`` (all data rows),
        ``profiled_row_count`` (rows that are not ragged), ``columns`` (in
        column order) and ``anomalies``.  The latter holds ``ragged_rows`` (by
        line), ``duplicate_headers`` (by first position), ``high_null_columns``
        (by column) and ``type_drift`` (by column, then line).  ``position``
        and ``column`` numbers are 1-based.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: An argument is out of range, the delimiter equals the
            quote character, or :mod:`csv` cannot parse the text.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    _check_character("quotechar", quotechar)
    if delimiter is not None:
        _check_character("delimiter", delimiter)
        if delimiter == quotechar:
            raise ValueError("delimiter and quotechar must differ")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise TypeError(
            f"high_null_threshold must be a number, got {type(high_null_threshold).__name__}"
        )
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be between 0 and 1, got {high_null_threshold}")

    if delimiter is None:
        delimiter = _infer_delimiter(text, quotechar)
    records = _records(text, delimiter, quotechar)
    header_line, header = records[0] if records else (None, [])
    width = len(header)

    rows: list[tuple[int, list[str]]] = []
    ragged = []
    for line, fields in records[1:]:
        if not fields and width == 1:
            fields = [""]
        if len(fields) == width:
            rows.append((line, fields))
        else:
            ragged.append({"line": line, "expected": width, "actual": len(fields)})

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    duplicates = [
        {"name": name, "line": header_line, "columns": found}
        for name, found in positions.items()
        if len(found) > 1
    ]

    columns = []
    high_null = []
    drift = []
    for index, name in enumerate(header):
        cells = [(line, fields[index]) for line, fields in rows]
        summary, column_drift = _profile_column(index + 1, name, cells)
        columns.append(summary)
        drift.extend(column_drift)
        if rows and summary["null_rate"] >= high_null_threshold:
            high_null.append(
                {"column": index + 1, "name": name, "null_rate": summary["null_rate"]}
            )

    line_break = _LINE_BREAK.search(text)
    return {
        "dialect": {
            "delimiter": delimiter,
            "quotechar": quotechar,
            # The first line break in the text, or None when there is none.
            "lineterminator": line_break.group() if line_break else None,
        },
        "header_line": header_line,
        "row_count": len(records[1:]),
        "profiled_row_count": len(rows),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
