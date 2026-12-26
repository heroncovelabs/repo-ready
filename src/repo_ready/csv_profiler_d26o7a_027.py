"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`io`, :mod:`re`, :mod:`datetime`).
The entry point is :func:`profile_csv_text`, which takes CSV text and returns a
JSON-serialisable ``dict``:

- ``dialect``: ``delimiter`` (sniffed from ``, ; TAB |``, default ``,``),
  ``quotechar`` (always ``"``) and ``line_terminator`` (``CRLF``, ``LF``,
  ``CR`` or ``none``);
- ``header``: the header names, stripped, in column order;
- ``row_count``: data rows, excluding the header and blank lines;
- ``columns``: one dict per header column, in header order, with ``name``,
  ``index`` (0-based), ``type``, ``null_count``, ``null_rate`` (rounded to 4
  places), ``distinct_count``, ``min`` and ``max``;
- ``anomalies``: dicts with ``kind``, ``line`` (1-based physical line where the
  offending record starts), ``column`` (name or ``None``) and ``detail``.

Anomaly kinds:

- ``duplicate_header``: a header name repeats an earlier one (reported at the
  header line, once per repeat);
- ``ragged_row``: a data row whose field count differs from the header;
- ``high_null_column``: a column whose null rate is at least
  ``high_null_threshold`` (reported at the header line);
- ``type_drift``: a value in a mixed column that does not fit the column's
  dominant type (see below).

Column types, narrowest first: ``empty`` (no non-null values), ``bool``
(true/false/yes/no/t/f/y/n/0/1), ``int``, ``float``, ``iso_date`` (strict
``YYYY-MM-DD``) and ``string``.  A column gets the first type that accepts
*every* non-null value, otherwise ``string``.

Type drift: only in ``string`` columns.  The dominant type is the concrete
type (checked in the order int, float, iso_date, bool, ties going to the
earlier one) that accepts the most non-null values.  If it accepts more than
half of them, every non-null value it rejects is reported as drift.  This way
one stray value in an integer column is reported instead of silently turning
the whole column into ``string``.

Null values are empty or whitespace-only cells.  Ragged rows are padded with
empty cells (short rows) or truncated (long rows) for column statistics, so
the statistics stay aligned with the header.  Blank lines are skipped.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = [
    "ANOMALY_KINDS",
    "COLUMN_TYPES",
    "profile_csv_text",
]

#: Column types, from the most specific to the most general.
COLUMN_TYPES = ("empty", "bool", "int", "float", "iso_date", "string")

#: Anomaly kinds reported in the ``anomalies`` list.
ANOMALY_KINDS = ("duplicate_header", "ragged_row", "high_null_column", "type_drift")

_DEFAULT_HIGH_NULL = 0.5
_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE = 65536
_FIT_ORDER = ("bool", "int", "float", "iso_date")
_DRIFT_ORDER = ("int", "float", "iso_date", "bool")
_BOOL_VALUES = frozenset({"true", "false", "yes", "no", "1", "0", "t", "f", "y", "n"})
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_null(value: str) -> bool:
    return value.strip() == ""


def _fits(value: str, kind: str) -> bool:
    """Return True when ``value`` (stripped) is accepted by the type ``kind``."""
    text = value.strip()
    if kind == "bool":
        return text.lower() in _BOOL_VALUES
    if kind == "int":
        return bool(_INT_RE.match(text))
    if kind == "float":
        return bool(_FLOAT_RE.match(text))
    if kind == "iso_date":
        if not _ISO_DATE_RE.match(text):
            return False
        try:
            date.fromisoformat(text)
        except ValueError:
            return False
        return True
    return True


def _column_type(non_null: list[str]) -> str:
    """Return the first type in ``_FIT_ORDER`` accepting every value, else ``string``."""
    if not non_null:
        return "empty"
    for kind in _FIT_ORDER:
        if all(_fits(value, kind) for value in non_null):
            return kind
    return "string"


def _drift_cells(non_null: list[tuple[int, str]]) -> tuple[str, list[tuple[int, str]]]:
    """Return ``(dominant_type, drifting cells)`` for a ``string`` column.

    ``non_null`` holds ``(line, value)`` pairs.  No cell drifts unless the
    dominant type accepts strictly more than half of the non-null values.
    """
    best_kind = ""
    best_count = 0
    for kind in _DRIFT_ORDER:
        count = sum(1 for _, value in non_null if _fits(value, kind))
        if count > best_count:
            best_kind, best_count = kind, count
    if not best_kind or best_count * 2 <= len(non_null):
        return "", []
    drifting = [(line, value) for line, value in non_null if not _fits(value, best_kind)]
    return best_kind, drifting


def _typed_bounds(kind: str, values: list[str]) -> tuple[Any, Any]:
    """Return ``(min, max)`` of the non-null stripped ``values`` for ``kind``.

    ``int`` and ``float`` bounds are numbers, ``iso_date`` and ``string`` bounds
    are strings (ISO dates order lexically), ``bool`` and ``empty`` have none.
    """
    if kind in ("bool", "empty") or not values:
        return None, None
    if kind == "int":
        numbers = [int(v) for v in values]
    elif kind == "float":
        numbers = [float(v) for v in values]
    else:
        return min(values), max(values)
    return min(numbers), max(numbers)


def _line_terminator(text: str) -> str:
    """Return the dominant line terminator style of ``text``."""
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    cr = text.count("\r") - crlf
    counts = {"CRLF": crlf, "LF": lf, "CR": cr}
    best = max(counts, key=lambda k: (counts[k], -list(counts).index(k)))
    return best if counts[best] else "none"


def _detect_delimiter(text: str) -> str:
    """Pick the delimiter that gives the most consistent field count on the first lines.

    Falls back to ``,`` when no candidate splits the sample into more than one
    field.  Ties are resolved by the order in ``_DELIMITERS``.
    """
    sample = text[:_SNIFF_SAMPLE]
    lines = [line for line in sample.splitlines() if line.strip()][:20]
    best, best_score = ",", -1
    for delim in _DELIMITERS:
        try:
            rows = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delim))
        except csv.Error:
            continue
        if not rows:
            continue
        widths = [len(r) for r in rows]
        if max(widths) < 2:
            continue
        modal, modal_count = Counter(widths).most_common(1)[0]
        score = modal * modal_count
        if score > best_score:
            best, best_score = delim, score
    return best


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Parse ``text`` into ``(start_line, fields)`` pairs, skipping blank lines.

    ``start_line`` is the 1-based physical line on which the record starts,
    which matters for quoted fields that span several lines.
    """
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records: list[tuple[int, list[str]]] = []
    # reader.line_num counts physical lines consumed so far, so the record
    # that follows starts on the line after the previous one ended.
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        if all(not f.strip() for f in fields):
            continue
        records.append((start, fields))
    return records


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    anomalies: list[dict[str, Any]],
    header_line: int,
    high_null_threshold: float,
) -> dict[str, Any]:
    """Build the report for one column and append its anomalies in place.

    ``cells`` holds one ``(line, raw value)`` pair per data record, already
    padded or truncated to the header width.
    """
    total = len(cells)
    null_count = sum(1 for _, value in cells if _is_null(value))
    non_null = [(line, value.strip()) for line, value in cells if not _is_null(value)]
    values = [value for _, value in non_null]
    kind = _column_type(values)
    if kind == "string":
        _, drifting = _drift_cells(non_null)
        for line, value in drifting:
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "detail": f"value {value!r} does not match the dominant type of column {name!r}",
                }
            )
    null_rate = round(null_count / total, 4) if total else 0.0
    if total and null_count / total >= high_null_threshold:
        anomalies.append(
            {
                "kind": "high_null_column",
                "line": header_line,
                "column": name,
                "detail": f"null rate {null_rate} is at or above threshold {high_null_threshold}",
            }
        )
    low, high = _typed_bounds(kind, values)
    return {
        "name": name,
        "index": index,
        "type": kind,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len(set(values)),
        "min": low,
        "max": high,
    }


def _duplicate_header_anomalies(header: list[str], header_line: int) -> list[dict[str, Any]]:
    seen: set[str] = set()
    anomalies: list[dict[str, Any]] = []
    for name in header:
        if name in seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "detail": f"header name {name!r} is repeated",
                }
            )
        seen.add(name)
    return anomalies


def profile_csv_text(
    text: str, *, high_null_threshold: float = _DEFAULT_HIGH_NULL
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serialisable report.

    The first non-blank record is the header.  ``high_null_threshold`` is the
    null rate (0 to 1 inclusive) at or above which a column is flagged.

    Raises :class:`ValueError` when ``text`` is not a string or when
    ``high_null_threshold`` is not a number between 0 and 1 inclusive.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    if isinstance(high_null_threshold, bool) or not isinstance(
        high_null_threshold, (int, float)
    ):
        raise ValueError("high_null_threshold must be a number")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be between 0 and 1, got {high_null_threshold}")

    delimiter = _detect_delimiter(text)
    dialect = {
        "delimiter": delimiter,
        "quotechar": '"',
        "line_terminator": _line_terminator(text),
    }
    records = _read_records(text, delimiter)
    if not records:
        return {
            "dialect": dialect,
            "header": [],
            "row_count": 0,
            "columns": [],
            "anomalies": [],
        }

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    anomalies = _duplicate_header_anomalies(header, header_line)
    width = len(header)
    data = records[1:]

    # Ragged rows are reported, then padded or truncated so that each column
    # keeps its position for the statistics below.
    padded: list[tuple[int, list[str]]] = []
    for line, fields in data:
        if len(fields) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "detail": f"row has {len(fields)} fields, header has {width}",
                }
            )
        padded.append((line, (fields + [""] * width)[:width]))

    columns = []
    for index, name in enumerate(header):
        cells = [(line, fields[index]) for line, fields in padded]
        columns.append(
            _profile_column(index, name, cells, anomalies, header_line, high_null_threshold)
        )

    # Report anomalies by position in the file, then by kind and column so the
    # ordering is stable regardless of how the checks above were ordered.
    anomalies.sort(key=lambda a: (a["line"], a["kind"], a["column"] or ""))
    return {
        "dialect": dialect,
        "header": header,
        "row_count": len(data),
        "columns": columns,
        "anomalies": anomalies,
    }
