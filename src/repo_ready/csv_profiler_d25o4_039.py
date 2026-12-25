"""Profile CSV text: dialect, column schema and data-quality anomalies.

Dialect
-------
Unless a delimiter is given, ``,``, ``;``, tab and ``|`` are tried.  The one
that splits the header into at least two fields and gives the largest share of
data rows with the header's width wins; ties go to the wider header, then to
the earlier candidate.  ``,`` is used when none splits the header.  Fields are
quoted with ``"``.

Records
-------
The first non-blank record is the header.  Every later record is a data row,
including blank lines: a blank line is one empty value in a one-column file and
a ragged row with zero fields otherwise.  Cells missing from a short row count
as nulls; extra cells of a long row are ignored.  A line number is the 1-based
physical line on which the record starts.

Types
-----
A value is null only when it is the empty string.  Other values are ``int``
(optionally signed ASCII digits), ``float`` (finite decimal or exponent
notation), ``bool`` (``true``/``false`` in any case), ``iso_date`` (a real
``YYYY-MM-DD`` date) or ``string``.  Values are not trimmed.

A column's ``type`` fits all of its non-null values: a mix of ``int`` and
``float`` is ``float`` and any other mix, or no values at all, is ``string``.
Its ``dominant_type`` is the most frequent kind, counting ``int`` and ``float``
together; ties go to the kind seen first.  A type-drift row holds a value that
does not fit the dominant type (nothing drifts from ``string``).

``min`` and ``max`` are taken over values of the column's type (lexicographic
for ``string``) and are ``None`` when there are no non-null values.

Only the Python standard library is used; results are fully deterministic.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")

_INT = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _classify(value: str) -> str:
    """Return the type name of one non-null cell."""
    if _FLOAT.fullmatch(value):
        # Numbers beyond float range cannot be bounded in JSON output.
        if not math.isfinite(float(value)):
            return "string"
        return "int" if _INT.fullmatch(value) else "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _ISO_DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, kind: str) -> int | float | bool | str:
    """Return ``value`` as the JSON-serializable form of ``kind``."""
    if kind == "int":
        # int() limits the digit count, so drop redundant leading zeros first.
        sign = -1 if value.startswith("-") else 1
        return sign * int(value.lstrip("+-").lstrip("0") or "0")
    if kind == "float":
        return float(value)
    if kind == "bool":
        return value.lower() == "true"
    return value


def _family(kind: str) -> str:
    return "float" if kind == "int" else kind


def _column_type(kinds: set[str]) -> str:
    if len(kinds) == 1:
        return next(iter(kinds))
    if kinds == {"int", "float"}:
        return "float"
    return "string"


def _dominant_type(kinds: list[str]) -> str:
    """Return the most frequent kind, merging ``int`` into numeric columns."""
    counts: dict[str, int] = {}
    for kind in kinds:
        family = _family(kind)
        counts[family] = counts.get(family, 0) + 1
    if not counts:
        return "string"
    # max() keeps the first of equal counts, i.e. the kind seen first.
    family = max(counts, key=counts.__getitem__)
    if family == "float" and "float" not in kinds:
        return "int"
    return family


def _records(text: str, delimiter: str) -> tuple[list[tuple[int, list[str]]], int | None]:
    """Parse ``text`` into ``(start_line, fields)`` pairs from the header on.

    The second item is the start line of a record whose quoted field is never
    closed, or ``None``.
    """
    at_end = False

    def lines():
        nonlocal at_end
        yield from io.StringIO(text, newline="")
        # A blank line after the input parses as an empty record unless a
        # quoted field is still open, in which case the field absorbs it.
        at_end = True
        yield "\n"

    reader = csv.reader(lines(), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    start = 1
    try:
        for row in reader:
            if at_end:
                if not row:
                    break
                records.append((start, row))
                return records, start
            if row or records:
                records.append((start, row))
            start = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"malformed CSV at line {reader.line_num}: {exc}") from exc
    return records, None


def _detect_delimiter(text: str) -> str:
    best = ","
    best_score = (False, -1.0, 0)
    for delimiter in CANDIDATE_DELIMITERS:
        try:
            records, open_line = _records(text, delimiter)
        except ValueError:
            continue
        if not records or len(records[0][1]) < 2:
            continue
        width = len(records[0][1])
        rows = records[1:]
        matching = sum(len(row) == width for _, row in rows)
        # A delimiter that leaves a quote open only wins if no other one splits.
        score = (open_line is None, matching / len(rows) if rows else 1.0, width)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict, list[dict]]:
    """Return the profile of one column and its type-drift entries.

    ``cells`` holds ``(line, value)`` for every non-null value of the column.
    """
    kinds = [_classify(value) for _, value in cells]
    column_type = _column_type(set(kinds))
    dominant = _dominant_type(kinds)
    values = [_convert(value, column_type) for _, value in cells]
    null_count = row_count - len(cells)
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "dominant_type": dominant,
        "null_count": null_count,
        "null_rate": null_count / row_count if row_count else 0.0,
        "distinct_count": len({value for _, value in cells}),
        "min": min(values, default=None),
        "max": max(values, default=None),
    }
    drift = []
    if dominant != "string":
        for (line, value), kind in zip(cells, kinds):
            # An int fits a float column, and dominant "int" means no floats.
            if kind == dominant or (dominant == "float" and kind == "int"):
                continue
            drift.append(
                {
                    "line": line,
                    "column": index,
                    "name": name,
                    "expected": dominant,
                    "actual": kind,
                    "value": value,
                }
            )
    return profile, drift


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and report data-quality anomalies.

    Args:
        text: CSV document; the first non-blank record is the header.
        delimiter: Field delimiter, or ``None`` to detect it.  Must be a single
            character other than ``"``, ``\\r`` or ``\\n``.
        high_null_threshold: A column is high-null when the file has data rows
            and its null rate is at least this value, from ``0`` to ``1``.

    Returns:
        A JSON-serializable dict with ``dialect`` (``delimiter``,
        ``quotechar``), ``row_count``, ``column_count``, ``columns`` (profiles
        in column order; ``index`` is 1-based) and ``anomalies`` holding
        ``ragged_rows`` (by line), ``duplicate_headers`` (by first column),
        ``high_null_columns`` (by column) and ``type_drift`` (by line, then
        column).

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: An argument is out of range, a quoted field is never
            closed or :mod:`csv` cannot parse ``text``.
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
        raise ValueError(f"high_null_threshold must be between 0 and 1, got {high_null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records, open_line = _records(text, delimiter)
    if open_line is not None:
        raise ValueError(f"unterminated quoted field in record starting at line {open_line}")
    header_line, header = records[0] if records else (1, [])
    rows = records[1:]
    width = len(header)

    ragged = []
    cells: list[list[tuple[int, str]]] = [[] for _ in header]
    for line, row in rows:
        if width == 1 and not row:
            row = [""]
        if len(row) != width:
            ragged.append({"line": line, "expected": width, "actual": len(row)})
        for position, value in enumerate(row[:width]):
            if value != "":
                cells[position].append((line, value))

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    duplicates = [
        {"line": header_line, "name": name, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    columns = []
    high_null = []
    drift = []
    for index, name in enumerate(header, start=1):
        profile, column_drift = _profile_column(index, name, cells[index - 1], len(rows))
        columns.append(profile)
        drift.extend(column_drift)
        if rows and profile["null_rate"] >= high_null_threshold:
            high_null.append({"column": index, "name": name, "null_rate": profile["null_rate"]})
    drift.sort(key=lambda entry: (entry["line"], entry["column"]))

    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": len(rows),
        "column_count": width,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
