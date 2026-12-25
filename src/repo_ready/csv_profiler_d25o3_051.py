"""Profile the dialect, schema and data quality of CSV text.

``profile_csv(text)`` parses CSV text with the standard :mod:`csv` module and
returns a plain dictionary that :func:`json.dumps` accepts.  Nothing is read
from disk and the result depends only on the arguments.

Parsing
-------
The first non-blank record is the header; a leading byte order mark is
dropped.  The delimiter is the candidate from ``,``, ``;``, tab and ``|``
that splits the header and gives the most records the header's width; ties go
to the wider header, then to the order above.  A header that no candidate
splits is a single comma-dialect column.  Blank lines are not rows and are
listed in ``blank_lines``.

All line numbers are 1-based physical lines.  A record whose quoted cells
span several lines is reported at the line where it starts.

Cells
-----
Cells are compared without surrounding whitespace.  Empty cells, cells
missing from short rows, and ``null``, ``none``, ``na``, ``n/a`` and ``nan``
in any case are null.  Other cells have the first matching type:

``bool``
    ``true`` or ``false`` in any case.
``int`` / ``float``
    ASCII decimal numbers within finite float range.  Numbers with redundant
    leading zeros, such as ``007``, are identifiers and therefore strings.
``iso_date``
    A real calendar date written ``YYYY-MM-DD``.
``string``
    Anything else.

Columns
-------
A column takes the type held by a strict majority of its non-null cells and
is ``string`` when there is none.  Integers and floats count together, and one
float makes a numeric column ``float``.  Cells that do not fit the column
type are type drift; integers fit ``float`` and everything fits ``string``.

``distinct_count`` counts distinct non-null cell texts.  ``min`` and ``max``
cover the cells that fit the column type (``None`` when there are none);
strings compare by code point and dates are rendered as ISO text.

Anomalies
---------
``ragged_rows``
    Rows whose cell count differs from the header's.  Surplus cells belong to
    no column and are not profiled.
``duplicate_headers``
    Header names used more than once, at the header's line.
``high_null_columns``
    Columns whose null rate reaches ``high_null_threshold``, at the header's
    line, with the line of every null cell in ``null_lines``.
``type_drift_rows``
    Cells that do not fit their column's type.

Columns are listed in header order, rows by line and then column.
"""

from __future__ import annotations

import csv
import io
import math
import re
from datetime import date

__all__ = ["DELIMITERS", "NULL_TOKENS", "profile_csv"]

#: Delimiters considered during detection, in order of preference.
DELIMITERS = (",", ";", "\t", "|")

#: Case-folded cell texts that count as null.
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})

_QUOTECHAR = '"'
_INT = re.compile(r"[+-]?(?:0|[1-9][0-9]*)")
_FLOAT = re.compile(
    r"[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")

#: A parsed record: the line it starts on and its cells.
_Record = tuple[int, list[str]]


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, object]:
    """Return the profile of ``text`` as a JSON-serializable dictionary.

    Args:
        text: The CSV document.  Empty or blank text gives a report without
            columns, rows or anomalies.
        delimiter: One-character delimiter to use instead of detecting it.
        high_null_threshold: Null rate, above 0 and at most 1, from which a
            column is reported as high-null.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: ``delimiter`` or ``high_null_threshold`` is out of range,
            or :mod:`csv` cannot parse the text.
    """
    _check_arguments(text, delimiter, high_null_threshold)
    text = text.removeprefix("\ufeff")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records, blank_lines, line_terminator = _parse(text, delimiter)

    header_line: int | None = None
    names: list[str] = []
    rows: list[_Record] = []
    if records:
        header_line, header = records[0]
        names = [name.strip() for name in header]
        rows = records[1:]

    columns: list[dict[str, object]] = []
    high_null: list[dict[str, object]] = []
    drift: list[dict[str, object]] = []
    for index, name in enumerate(names):
        cells = [
            (line, row[index].strip() if index < len(row) else "") for line, row in rows
        ]
        column, null_lines, column_drift = _profile_column(index + 1, name, cells)
        columns.append(column)
        drift.extend(column_drift)
        if rows and column["null_rate"] >= high_null_threshold:
            high_null.append(
                {
                    "line": header_line,
                    "column": index + 1,
                    "name": name,
                    "null_rate": column["null_rate"],
                    "null_lines": null_lines,
                }
            )
    drift.sort(key=lambda item: (item["line"], item["column"]))

    anomalies = {
        "ragged_rows": [
            {"line": line, "expected": len(names), "actual": len(row)}
            for line, row in rows
            if len(row) != len(names)
        ],
        "duplicate_headers": _duplicate_headers(header_line, names),
        "high_null_columns": high_null,
        "type_drift_rows": drift,
    }
    return {
        "dialect": {
            "delimiter": delimiter,
            "quotechar": _QUOTECHAR,
            "line_terminator": line_terminator,
        },
        "header_line": header_line,
        "row_count": len(rows),
        "column_count": len(names),
        "blank_lines": blank_lines,
        "columns": columns,
        "anomalies": anomalies,
        "ok": not any(anomalies.values()),
    }


def _check_arguments(text: object, delimiter: object, threshold: object) -> None:
    """Raise unless the arguments of :func:`profile_csv` are usable."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    if delimiter is not None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be a string, got {type(delimiter).__name__}")
        if len(delimiter) != 1 or delimiter in '\r\n"':
            raise ValueError("delimiter must be one character other than a quote or newline")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError(
            f"high_null_threshold must be a number, got {type(threshold).__name__}"
        )
    if not 0 < threshold <= 1:
        raise ValueError("high_null_threshold must be above 0 and at most 1")


def _parse(text: str, delimiter: str) -> tuple[list[_Record], list[int], str | None]:
    """Return the non-blank records, blank line numbers and line terminator."""
    # newline="" keeps terminators intact, so line_num counts physical lines.
    lines = list(io.StringIO(text, newline=""))
    reader = csv.reader(lines, delimiter=delimiter, quotechar=_QUOTECHAR)
    records: list[_Record] = []
    blank_lines: list[int] = []
    last_lines: list[str] = []
    line = 1
    try:
        for cells in reader:
            # An explicitly quoted empty cell parses as [""] and is a real row.
            if not cells or (len(cells) == 1 and cells[0].isspace()):
                blank_lines.append(line)
            else:
                records.append((line, cells))
            last_lines.append(lines[reader.line_num - 1])
            line = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"invalid CSV in record starting at line {line}: {exc}") from exc
    return records, blank_lines, _line_terminator(last_lines)


def _detect_delimiter(text: str) -> str:
    """Return the candidate delimiter that splits ``text`` most consistently."""
    best = DELIMITERS[0]
    best_score = (0, 0)
    for candidate in DELIMITERS:
        try:
            records, _, _ = _parse(text, candidate)
        except ValueError:
            # A wrong delimiter can yield cells beyond csv's field size limit.
            continue
        width = len(records[0][1]) if records else 0
        if width < 2:
            continue
        score = (sum(len(cells) == width for _, cells in records), width)
        if score > best_score:
            best, best_score = candidate, score
    return best


def _line_terminator(last_lines: list[str]) -> str | None:
    """Return the most common ending of the records' last lines, if any.

    Only record ends count: newlines inside quoted cells are data.
    """
    counts = {"\n": 0, "\r\n": 0, "\r": 0}
    for line in last_lines:
        ending = line[len(line.rstrip("\r\n")) :]
        if ending:
            counts[ending] += 1
    best = max(counts, key=counts.__getitem__)
    return best if counts[best] else None


def _duplicate_headers(line: int | None, names: list[str]) -> list[dict[str, object]]:
    """Return the repeated header names in order of first appearance."""
    positions: dict[str, list[int]] = {}
    for position, name in enumerate(names, start=1):
        positions.setdefault(name, []).append(position)
    return [
        {"line": line, "name": name, "columns": found}
        for name, found in positions.items()
        if len(found) > 1
    ]


def _classify(cell: str) -> tuple[str, object]:
    """Return the type of a stripped non-null cell and its comparable value."""
    folded = cell.casefold()
    if folded in ("true", "false"):
        return "bool", folded == "true"
    if _FLOAT.fullmatch(cell):
        number = float(cell)
        if math.isfinite(number):
            if _INT.fullmatch(cell):
                return "int", int(cell)
            return "float", number
    elif _ISO_DATE.fullmatch(cell):
        try:
            date.fromisoformat(cell)
        except ValueError:
            pass
        else:
            return "iso_date", cell
    return "string", cell


def _infer_type(counts: dict[str, int]) -> str:
    """Return the strict-majority type for the per-type cell counts."""
    total = sum(counts.values())
    if (counts["int"] + counts["float"]) * 2 > total:
        return "float" if counts["float"] else "int"
    for kind in ("bool", "iso_date"):
        if counts[kind] * 2 > total:
            return kind
    return "string"


def _profile_column(
    position: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict[str, object], list[int], list[dict[str, object]]]:
    """Return one column's profile, its null lines and its type-drift cells."""
    null_lines: list[int] = []
    typed: list[tuple[int, str, str, object]] = []
    counts = {"int": 0, "float": 0, "bool": 0, "iso_date": 0, "string": 0}
    for line, cell in cells:
        if cell.casefold() in NULL_TOKENS:
            null_lines.append(line)
            continue
        kind, value = _classify(cell)
        counts[kind] += 1
        typed.append((line, cell, kind, value))

    column_type = _infer_type(counts)
    values: list = []
    drift: list[dict[str, object]] = []
    for line, cell, kind, value in typed:
        if column_type == "string":
            values.append(cell)
        elif kind == column_type:
            values.append(value)
        elif column_type == "float" and kind == "int":
            values.append(float(cell))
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

    column = {
        "position": position,
        "name": name,
        "type": column_type,
        "type_counts": counts,
        "null_count": len(null_lines),
        "null_rate": len(null_lines) / len(cells) if cells else 0.0,
        "distinct_count": len({cell for _, cell, _, _ in typed}),
        "min": min(values, default=None),
        "max": max(values, default=None),
    }
    return column, null_lines, drift
