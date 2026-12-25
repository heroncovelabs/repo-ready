"""Profile the dialect, schema and data quality of CSV text.

:func:`profile_csv` treats the first non-blank record as the header and every
later non-blank record as a data row. It returns a plain dict that can be
passed straight to :func:`json.dumps`.

Dialect: the delimiter is the one of ``DELIMITERS`` that splits the header and
gives the most rows the same width as the header; ties go to the wider header,
then to ``DELIMITERS`` order. Fields are quoted with ``"``. A leading byte
order mark is dropped, and whitespace around cells and header names is ignored.

Types: every non-null cell is classified as one of ``TYPES``:

- ``int``: ASCII digits with an optional sign;
- ``float``: a finite decimal or exponent number;
- ``bool``: ``true`` or ``false`` in any case;
- ``iso_date``: a valid ``YYYY-MM-DD`` calendar date;
- ``string``: anything else.

A column takes the type shared by more than half of its non-null cells, where
int and float cells count together as ``float`` (or as ``int`` when there are
no float cells). Without such a majority the column is a ``string`` column.
Cells that do not fit a non-string column are type drift; every cell fits a
``string`` column.

Nulls: a cell is null when it is blank, one of ``NULL_TOKENS`` in any case, or
missing because its row is too short.

Line numbers are 1-based physical lines of the input. A record whose quoted
field spans several lines is reported at the line where the record starts.
Column indexes are 0-based.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from collections.abc import Iterator
from datetime import date

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

# Column types in the order they are listed in ``type_counts``.
TYPES = ("int", "float", "bool", "iso_date", "string")

# Candidate delimiters in order of preference.
DELIMITERS = (",", ";", "\t", "|")

# Lower-case cell texts, besides blank cells, that count as null.
NULL_TOKENS = ("n/a", "na", "nan", "none", "null")

# Columns whose null rate is at least this value are reported.
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_QUOTECHAR = '"'
_LINE_TERMINATORS = ("\n", "\r\n", "\r")
_LINE_TERMINATOR_RE = re.compile(r"\r\n|\n|\r")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")

# Longer integers may not fit in a float, nor convert to and from text.
_MAX_INT_LENGTH = 308


def _records(text: str, delimiter: str) -> Iterator[tuple[int, list[str]]]:
    """Yield the starting line and stripped cells of each non-blank record."""
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, quotechar=_QUOTECHAR, skipinitialspace=True
    )
    while True:
        line = reader.line_num + 1
        try:
            cells = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            raise ValueError(f"invalid CSV at line {line}: {exc}") from exc
        if cells:
            yield line, [cell.strip() for cell in cells]


def _detect_delimiter(text: str) -> str:
    best = DELIMITERS[0]
    best_score = (-1, 0)
    for delimiter in DELIMITERS:
        try:
            records = _records(text, delimiter)
            _, header = next(records, (0, []))
            if len(header) < 2:
                continue
            widths = [len(cells) for _, cells in records]
        except ValueError:
            continue
        # Compare shares, not counts: quoting can change the number of records.
        share = widths.count(len(header)) / len(widths) if widths else 1.0
        score = (share, len(header))
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _detect_line_terminator(text: str) -> str | None:
    counts = Counter(_LINE_TERMINATOR_RE.findall(text))
    if not counts:
        return None
    return max(_LINE_TERMINATORS, key=lambda terminator: counts[terminator])


def _is_null(cell: str) -> bool:
    return not cell or cell.lower() in NULL_TOKENS


def _cell_type(cell: str) -> str:
    if len(cell) <= _MAX_INT_LENGTH and _INT_RE.fullmatch(cell):
        return "int"
    if _FLOAT_RE.fullmatch(cell) and math.isfinite(float(cell)):
        return "float"
    if cell.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(cell):
        try:
            date.fromisoformat(cell)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(counts: Counter[str]) -> str:
    candidates = {
        "float" if counts["float"] else "int": counts["int"] + counts["float"],
        "bool": counts["bool"],
        "iso_date": counts["iso_date"],
    }
    total = sum(counts.values())
    for name, count in candidates.items():
        if count * 2 > total:
            return name
    return "string"


def _fits(cell_type: str, column_type: str) -> bool:
    return column_type in ("string", cell_type) or (column_type == "float" and cell_type == "int")


def _convert(cell: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(cell)
    if column_type == "float":
        return float(cell)
    if column_type == "bool":
        return cell.lower() == "true"
    return cell  # ISO dates sort chronologically as text.


def profile_csv(text: str, *, high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The report has these keys:

    - ``dialect``: ``delimiter``, ``quotechar`` and ``line_terminator`` (the
      most common one, ``None`` when the text has a single line);
    - ``header_line``: line of the header, ``None`` when there is no record;
    - ``row_count``: number of data rows;
    - ``columns``: in column order, each with ``index``, ``name``, ``type``,
      ``null_count``, ``null_rate``, ``distinct_count`` (different non-null
      values after conversion to the column type, so ``true`` and ``TRUE``
      are one value; drifting cells are compared as text), ``min`` and ``max`` (over the cells that fit the type,
      ``None`` when there are none) and ``type_counts``;
    - ``anomalies``: ``ragged_rows`` in line order, ``duplicate_headers`` and
      ``high_null_columns`` in column order, and ``type_drift`` in column
      then line order.

    Raises:
        TypeError: When ``text`` is not a string or ``high_null_threshold`` is
            not a number.
        ValueError: When ``high_null_threshold`` is not above 0 and at most 1,
            or the text cannot be parsed as CSV.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise TypeError("high_null_threshold must be a number")
    if not 0 < high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be above 0 and at most 1")

    text = text.removeprefix("\ufeff")
    delimiter = _detect_delimiter(text)
    records = _records(text, delimiter)
    header_line, header = next(records, (None, []))
    rows = list(records)

    ragged_rows = [
        {"line": line, "expected": len(header), "actual": len(cells)}
        for line, cells in rows
        if len(cells) != len(header)
    ]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "line": header_line, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    columns: list[dict] = []
    high_null_columns: list[dict] = []
    type_drift: list[dict] = []
    for index, name in enumerate(header):
        typed = [
            (line, cells[index], _cell_type(cells[index]))
            for line, cells in rows
            if index < len(cells) and not _is_null(cells[index])
        ]
        counts = Counter(cell_type for _, _, cell_type in typed)
        column_type = _column_type(counts)
        values = []
        drifted = set()
        for line, cell, cell_type in typed:
            if _fits(cell_type, column_type):
                values.append(_convert(cell, column_type))
            else:
                drifted.add(cell)
                type_drift.append(
                    {
                        "line": line,
                        "index": index,
                        "name": name,
                        "expected": column_type,
                        "actual": cell_type,
                        "value": cell,
                    }
                )
        null_count = len(rows) - len(typed)
        null_rate = null_count / len(rows) if rows else 0.0
        if null_rate >= high_null_threshold:
            high_null_columns.append({"index": index, "name": name, "null_rate": null_rate})
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len(set(values)) + len(drifted),
                "min": min(values, default=None),
                "max": max(values, default=None),
                "type_counts": {cell_type: counts[cell_type] for cell_type in TYPES},
            }
        )

    return {
        "dialect": {
            "delimiter": delimiter,
            "quotechar": _QUOTECHAR,
            "line_terminator": _detect_line_terminator(text),
        },
        "header_line": header_line,
        "row_count": len(rows),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null_columns,
            "type_drift": type_drift,
        },
    }
