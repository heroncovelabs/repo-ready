"""Profile CSV text and flag data-quality anomalies deterministically.

:func:`profile_csv` sniffs the dialect (delimiter and quote character), treats
the first non-blank record as the header, and infers for every column its
type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null rate,
distinct count and min/max bounds.  Only the standard library :mod:`csv`
module is used for parsing.

A column's type is the most common type among its non-null values, with
``int`` values counted as ``float`` when the column also holds floats.  Ties
are broken by the order of :data:`TYPES`.  Non-null values that do not fit
the column type are reported as ``type_drift`` anomalies; bounds are computed
over the fitting values only.

Anomalies carry exact 1-based physical line numbers (the line a record starts
on, so quoted multi-line fields are handled).  Kinds are:

* ``duplicate_header`` -- a header name used by more than one column;
* ``ragged_row`` -- a record whose field count differs from the header's
  (missing cells count as nulls, extra cells are ignored);
* ``type_drift`` -- a value whose type does not match its column type;
* ``high_null`` -- a column whose null rate exceeds the threshold.

The report is a plain dict of JSON-serializable values with columns in header
order and anomalies in a stable order.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

BOOL = "bool"
INT = "int"
FLOAT = "float"
ISO_DATE = "iso_date"
STRING = "string"
TYPES = (BOOL, INT, FLOAT, ISO_DATE, STRING)

DEFAULT_HIGH_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 64 * 1024
_BOOL_VALUES = {"true": True, "false": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(
    r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+"
)
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def is_null(value: str) -> bool:
    """Return whether ``value`` is empty or a common null token."""
    return value.strip().lower() in NULL_TOKENS


def infer_value_type(value: str) -> str:
    """Return the type name of a single non-null cell value."""
    text = value.strip()
    if text.lower() in _BOOL_VALUES:
        return BOOL
    if _INT_RE.fullmatch(text):
        return INT
    if _FLOAT_RE.fullmatch(text):
        return FLOAT
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return STRING
        return ISO_DATE
    return STRING


def _convert(value: str, column_type: str) -> Any:
    """Convert a cell to a comparable value of ``column_type``."""
    text = value.strip()
    if column_type == BOOL:
        return _BOOL_VALUES[text.lower()]
    if column_type == INT:
        return int(text)
    if column_type == FLOAT:
        return float(text)
    # ISO dates sort correctly as text, and are reported as text.
    return text


def _fits(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type == INT and column_type == FLOAT)


def _column_type(value_types: list[str]) -> str:
    counts = Counter(value_types)
    if not counts:
        return STRING
    if counts[FLOAT] and counts[INT]:
        counts[FLOAT] += counts.pop(INT)
    return max(TYPES, key=lambda name: (counts[name], -TYPES.index(name)))


def sniff_dialect(text: str) -> tuple[str, str]:
    """Return ``(delimiter, quotechar)`` for ``text``, defaulting to CSV."""
    try:
        dialect = csv.Sniffer().sniff(
            text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS
        )
    except csv.Error:
        return ",", '"'
    return dialect.delimiter, dialect.quotechar or '"'


def _records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every record on a non-blank line."""
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar
    )
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        blank_line = len(fields) <= 1 and not "".join(fields).strip()
        if not blank_line:
            records.append((start_line, fields))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` overrides dialect sniffing.  Columns whose null rate is
    strictly greater than ``high_null_threshold`` are flagged ``high_null``.
    """
    if delimiter is None:
        delimiter, quotechar = sniff_dialect(text)
    else:
        quotechar = '"'
    records = _records(text, delimiter, quotechar)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)

    header_anomalies: list[dict[str, Any]] = []
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            header_anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "indices": indices,
                }
            )

    # cells[i] holds (line, raw value) for every non-null cell of column i.
    cells: list[list[tuple[int, str]]] = [[] for _ in range(width)]
    null_lines: list[list[int]] = [[] for _ in range(width)]
    ragged: list[dict[str, Any]] = []
    for line, fields in rows:
        if len(fields) != width:
            ragged.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": width,
                    "actual": len(fields),
                }
            )
        for index in range(width):
            value = fields[index] if index < len(fields) else ""
            if is_null(value):
                null_lines[index].append(line)
            else:
                cells[index].append((line, value))

    row_count = len(rows)
    columns = []
    drift: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        typed = [(line, value, infer_value_type(value)) for line, value in cells[index]]
        column_type = _column_type([value_type for _, _, value_type in typed])
        fitting = [
            _convert(value, column_type)
            for _, value, value_type in typed
            if _fits(value_type, column_type)
        ]
        null_rate = round(len(null_lines[index]) / row_count, 6) if row_count else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines[index]),
                "null_rate": null_rate,
                "distinct_count": len({value.strip() for _, value in cells[index]}),
                "min": min(fitting) if fitting else None,
                "max": max(fitting) if fitting else None,
            }
        )
        for line, _, value_type in typed:
            if not _fits(value_type, column_type):
                drift.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "index": index,
                        "expected": column_type,
                        "actual": value_type,
                    }
                )
        if null_rate > high_null_threshold:
            high_null.append(
                {
                    "kind": "high_null",
                    "column": name,
                    "index": index,
                    "null_rate": null_rate,
                    "lines": null_lines[index],
                }
            )

    # Row-level anomalies in document order, ragged before drift on a line.
    row_anomalies = sorted(
        ragged + drift, key=lambda item: (item["line"], item.get("index", -1))
    )
    report["header_line"] = header_line
    report["row_count"] = row_count
    report["columns"] = columns
    report["anomalies"] = header_anomalies + row_anomalies + high_null
    return report
