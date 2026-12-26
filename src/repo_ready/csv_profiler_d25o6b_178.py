"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`).  :func:`profile_csv` takes CSV text and
returns a JSON-serializable report dictionary with:

- ``dialect``: the delimiter, quote character and line terminator style used
  for parsing (``delimiter`` is sniffed from a fixed candidate list);
- ``columns``: one entry per header column, in header order, each with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  ``null_count``, ``null_rate``, ``distinct_count`` and ``min``/``max`` bounds
  (numeric for int/float, ISO strings for iso_date, lexicographic for string,
  ``None`` for bool or when every value is null);
- ``anomalies``: a list of dictionaries sorted by ``line`` then ``kind``:
  ``ragged_row`` (row length differs from the header), ``duplicate_header``
  (a header name repeated; reported at the header line), ``high_null_column``
  (null rate above the threshold) and ``type_drift`` (a value that does not
  match the type inferred for its column).

Line numbers are 1-based physical line numbers of the CSV text (a quoted
multi-line record reports the line where the record starts).

Type inference rules, applied to non-empty cells after stripping whitespace:

- ``bool``: ``true``/``false`` (case-insensitive) only;
- ``int``: optional sign followed by digits;
- ``float``: any finite number accepted by ``float`` that is not an int;
- ``iso_date``: ``YYYY-MM-DD`` that :meth:`datetime.date.fromisoformat` accepts;
- ``string``: anything else.

The column type is the most specific kind (``bool``, ``iso_date``, ``int``,
``float``) that fits every non-null value; ``int`` widens to ``float``.  When
no kind fits every value, the first kind in that order that fits at least half
of the non-null values is the dominant type, and the remaining values are
reported as ``type_drift``.  When no kind reaches half, the column is
``string`` and nothing drifts.  A ``string`` column never reports drift.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = [
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "profile_csv",
]

#: Null rate strictly above which a column is flagged ``high_null_column``.
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_DELIMITER_CANDIDATES = (",", ";", "\t", "|")
_INT_RE = re.compile(r"[+-]?\d+")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = ("true", "false")


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(f"high_null_threshold must be a number, got {threshold!r}")
    if math.isnan(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"high_null_threshold must be within [0, 1], got {threshold!r}")
    return float(threshold)


def _sniff_delimiter(text: str) -> str:
    """Pick the candidate delimiter that splits the first line into most fields.

    Ties keep the earlier candidate, so the choice is deterministic.  Falls back
    to ``,`` when no candidate appears in the first line.
    """
    first_line = text.splitlines()[0] if text else ""
    best, best_count = ",", 0
    for candidate in _DELIMITER_CANDIDATES:
        count = first_line.count(candidate)
        if count > best_count:
            best, best_count = candidate, count
    return best


def _line_terminator(text: str) -> str:
    if "\r\n" in text:
        return "\\r\\n"
    if "\r" in text:
        return "\\r"
    if "\n" in text:
        return "\\n"
    return "none"


def _kind(value: str) -> str:
    """Return the narrowest kind of one non-empty stripped value."""
    lowered = value.lower()
    if lowered in _BOOL_VALUES:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
            return "iso_date"
        except ValueError:
            return "string"
    try:
        number = float(value)
    except ValueError:
        return "string"
    if math.isfinite(number):
        return "float"
    return "string"


def _matches(kind: str, column_type: str) -> bool:
    """Return whether a value of ``kind`` fits a column of ``column_type``."""
    if column_type == "string":
        return True
    if column_type == "float":
        return kind in ("int", "float")
    return kind == column_type


def _column_type(values: list[str]) -> str:
    """Infer a column type from its non-null values.

    A type that fits every value wins (``bool``, ``iso_date``, ``int``, then
    ``float``).  Otherwise the first type in the order bool, iso_date, int,
    float that fits at least half the values is the dominant type, and the
    remaining values are drift.  When none fits half, the column is ``string``.
    """
    if not values:
        return "string"
    kinds = [_kind(value) for value in values]
    for candidate in ("bool", "iso_date", "int", "float"):
        if all(_matches(kind, candidate) for kind in kinds):
            return candidate
    for candidate in ("bool", "iso_date", "int", "float"):
        if 2 * sum(_matches(kind, candidate) for kind in kinds) >= len(kinds):
            return candidate
    return "string"


def _bounds(column_type: str, values: list[str]) -> tuple[object, object]:
    """Return ``(min, max)`` of the non-null values for the inferred type."""
    if not values or column_type == "bool":
        return None, None
    if column_type == "int":
        numbers = [int(v) for v in values]
        return min(numbers), max(numbers)
    if column_type == "float":
        numbers = [float(v) for v in values]
        return min(numbers), max(numbers)
    # iso_date strings sort chronologically; string columns sort lexicographically.
    return min(values), max(values)


def profile_csv(
    text: str,
    *,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, object]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first record is the header.  Blank lines are ignored.  Raises
    :class:`ValueError` when ``text`` is not a string or ``high_null_threshold``
    is not a number within ``[0, 1]``.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    threshold = _validate_threshold(high_null_threshold)

    delimiter = _sniff_delimiter(text)
    dialect = {
        "delimiter": delimiter,
        "quotechar": '"',
        "line_terminator": _line_terminator(text),
    }
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)

    header: list[str] | None = None
    header_line = 0
    rows: list[tuple[int, list[str]]] = []
    for row in reader:
        # reader.line_num is the last physical line of the record; newlines
        # embedded in quoted cells push the record's first line back.
        start = reader.line_num - _embedded_newlines(row)
        if not row:
            continue
        if header is None:
            header = [cell.strip() for cell in row]
            header_line = start
            continue
        rows.append((start, [cell.strip() for cell in row]))

    if header is None:
        return {
            "dialect": dialect,
            "row_count": 0,
            "columns": [],
            "anomalies": [],
        }

    anomalies: list[dict[str, object]] = []
    seen: Counter[str] = Counter(header)
    for name in dict.fromkeys(header):
        if seen[name] > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "detail": f"header {name!r} appears {seen[name]} times",
                }
            )

    width = len(header)
    for line, row in rows:
        if len(row) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "detail": f"row has {len(row)} fields, header has {width}",
                }
            )

    row_count = len(rows)
    columns: list[dict[str, object]] = []
    for index, name in enumerate(header):
        cells = [row[index] if index < len(row) else "" for _, row in rows]
        present = [(line, cell) for (line, _), cell in zip(rows, cells) if cell]
        values = [cell for _, cell in present]
        column_type = _column_type(values)
        null_count = row_count - len(values)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        conforming = [v for v in values if _matches(_kind(v), column_type)]
        low, high = _bounds(column_type, conforming)
        columns.append(
            {
                "name": name,
                "index": index,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len(set(values)),
                "min": low,
                "max": high,
            }
        )
        if null_rate > threshold:
            anomalies.append(
                {
                    "kind": "high_null_column",
                    "line": header_line,
                    "column": name,
                    "detail": f"null rate {null_rate} exceeds {threshold}",
                }
            )
        for line, value in present:
            kind = _kind(value)
            if not _matches(kind, column_type):
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "detail": f"value {value!r} is {kind}, column is {column_type}",
                    }
                )

    anomalies.sort(key=lambda a: (a["line"], a["kind"], str(a["column"])))
    return {
        "dialect": dialect,
        "row_count": row_count,
        "columns": columns,
        "anomalies": anomalies,
    }


_NEWLINE_RE = re.compile(r"\r\n|\r|\n")


def _embedded_newlines(row: list[str]) -> int:
    """Return how many line breaks sit inside the cells of one record."""
    return sum(len(_NEWLINE_RE.findall(cell)) for cell in row)
