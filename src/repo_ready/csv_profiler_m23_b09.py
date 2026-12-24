"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

The profiler parses CSV text with the standard library :mod:`csv` module
only.  The first non-blank record is the header; every later non-blank record
is a data row.  Blank lines are ignored but still count towards line numbers,
and a quoted field spanning several lines is reported at the line where its
record starts.  All line numbers are 1-based physical lines of the input.

Dialect
-------
Unless ``delimiter`` is given, the delimiter is the candidate in
:data:`DELIMITERS` that splits the header record into the most fields; ties
go to the earlier candidate, so plain single-column input uses ``","``.

Cell types
----------
A cell is *null* when, after stripping whitespace, it is empty or one of
:data:`NULL_TOKENS` (case-insensitive).  Other cells are classified, in
order, as ``bool`` (``true``/``false``, case-insensitive), ``int``,
``float`` (finite decimal or exponent notation), ``iso_date`` (a valid
``YYYY-MM-DD`` calendar date) or ``string``.

A column's type is the most common non-null cell type.  When a column holds
both ``int`` and ``float`` cells the ints are counted as floats.  Ties go to
the more general type (``string`` > ``iso_date`` > ``float`` > ``int`` >
``bool``) and a column with no non-null cells is ``string``.  Cells that do
not conform to the column type (an ``int`` conforms to ``float``) are
*type drift*.  ``min`` and ``max`` cover conforming cells only and are
``None`` when there are none; ``iso_date`` bounds are ISO strings.

Missing trailing cells of a short (ragged) row count as nulls; surplus cells
of a long row are ignored for profiling.

Anomalies
---------
``ragged_row``
    A data row whose field count differs from the header's.
``duplicate_header``
    A header name already used by an earlier column (reported at the header
    line for each repeat).
``high_null_column``
    A column whose null rate exceeds ``high_null_threshold`` (reported at the
    header line).
``type_drift``
    A cell that does not conform to its column's inferred type.

Every anomaly is a dict with ``kind``, ``line``, ``column`` (the column name,
or ``None`` for ``ragged_row``) and ``message``.  Anomalies are sorted by
line, then column order, then kind; columns are listed in header order.  The
report contains only JSON-serializable values and is fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

DELIMITERS = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})
# Ordered from most specific to most general; later types win ties.
TYPES = ("bool", "int", "float", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def _cell_type(value: str) -> str:
    """Classify a non-null cell as one of :data:`TYPES`."""
    value = value.strip()
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or (cell_type == "int" and column_type == "float")


def _convert(value: str, column_type: str):
    """Return the comparable, JSON-serializable form of a conforming cell."""
    value = value.strip()
    if column_type == "bool":
        return value.lower() == "true"
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    return value


def _infer_type(type_counts: Counter) -> str:
    counts = Counter(type_counts)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    present = [name for name in TYPES if counts[name]]
    if not present:
        return "string"
    return max(present, key=lambda name: (counts[name], TYPES.index(name)))


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record in ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        if fields:
            records.append((start, fields))
    return records


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    best, best_count = DELIMITERS[0], 0
    for candidate in DELIMITERS:
        count = len(next(csv.reader([first_line], delimiter=candidate), []))
        if count > best_count:
            best, best_count = candidate, count
    return best


def _anomaly(kind: str, line: int, column: str | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and detect data-quality anomalies.

    Args:
        text: The CSV document.  Raises ``TypeError`` when it is not a ``str``.
        delimiter: A single-character field delimiter; detected from the
            header when ``None``.
        high_null_threshold: A column whose null rate is strictly greater
            than this value is reported as ``high_null_column``.  Must be a
            number between ``0`` and ``1``.

    Returns:
        A dict with ``dialect`` (``delimiter`` and ``quotechar``),
        ``header_line`` (``None`` for empty input), ``row_count``,
        ``column_count``, ``columns`` (one profile per header column, in
        order) and ``anomalies`` (sorted as described in the module
        docstring).  Each column profile holds ``index`` (0-based), ``name``,
        ``type``, ``type_counts``, ``null_count``, ``null_rate`` (rounded to
        six decimals), ``distinct_count`` (distinct stripped non-null
        values), ``min`` and ``max``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None and (not isinstance(delimiter, str) or len(delimiter) != 1):
        raise ValueError(f"delimiter must be a single character, got {delimiter!r}")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise TypeError(f"high_null_threshold must be a number, got {type(high_null_threshold).__name__}")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be between 0 and 1, got {high_null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    # Each anomaly is stored with a (line, column index, kind) sort key;
    # row-level anomalies sort before the row's first column.
    keyed: list[tuple[tuple[int, int, str], dict]] = []

    seen: set[str] = set()
    for index, name in enumerate(header):
        if name in seen:
            message = f"duplicate header name {name!r} at column {index + 1}"
            keyed.append(((header_line, index, "duplicate_header"), _anomaly("duplicate_header", header_line, name, message)))
        seen.add(name)

    for line, fields in rows:
        if len(fields) != width:
            message = f"expected {width} fields, found {len(fields)}"
            keyed.append(((line, -1, "ragged_row"), _anomaly("ragged_row", line, None, message)))

    columns = []
    for index, name in enumerate(header):
        cells = [(line, fields[index]) for line, fields in rows if index < len(fields)]
        values = [(line, value, _cell_type(value)) for line, value in cells if not _is_null(value)]
        type_counts = Counter(cell_type for _, _, cell_type in values)
        column_type = _infer_type(type_counts)

        bounds = []
        for line, value, cell_type in values:
            if _conforms(cell_type, column_type):
                bounds.append(_convert(value, column_type))
            else:
                message = f"value {value.strip()!r} is {cell_type}, expected {column_type}"
                keyed.append(((line, index, "type_drift"), _anomaly("type_drift", line, name, message)))

        null_count = len(rows) - len(values)
        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        if rows and null_rate > high_null_threshold:
            message = f"null rate {null_rate} exceeds threshold {high_null_threshold}"
            keyed.append(((header_line, index, "high_null_column"), _anomaly("high_null_column", header_line, name, message)))

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "type_counts": {cell_type: type_counts[cell_type] for cell_type in TYPES},
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value.strip() for _, value, _ in values}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )

    keyed.sort(key=lambda item: item[0])
    report.update(
        header_line=header_line,
        row_count=len(rows),
        column_count=width,
        columns=columns,
        anomalies=[anomaly for _, anomaly in keyed],
    )
    return report
