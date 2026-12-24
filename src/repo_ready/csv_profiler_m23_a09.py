"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still count towards line
numbers, and a record that spans several physical lines (a quoted field with
an embedded newline) is reported at the line where it starts.

Dialect
-------
Unless ``delimiter`` is given, it is chosen from ``,``, ``;``, tab and ``|``
as the candidate that splits the header line into the most fields; ties go
to the earlier candidate.

Column profiles
---------------
Cells are stripped of surrounding whitespace.  A cell is null when it is
empty or one of ``na``, ``n/a``, ``null`` or ``none`` (case-insensitive);
cells missing from a short row are null too.  Every other cell is classified
as ``bool`` (``true``/``false``), ``int``, ``float`` (finite decimal or
exponent notation), ``iso_date`` (a valid ``YYYY-MM-DD`` date) or ``string``.

A column's type is its most common cell kind, where ``int`` cells count as
``float`` when the column also holds ``float`` cells.  A tie for the most
common kind, or a column without non-null cells, yields ``string``.  The
profile also reports the null rate, the number of distinct non-null values
and the ``min``/``max`` of the cells that match the column type (numeric for
``int``/``float``, ``false`` < ``true`` for ``bool``, lexicographic for
``iso_date`` and ``string``).

Anomalies
---------
``ragged_row``
    A data row whose field count differs from the header's.
``duplicate_header``
    A header name (after stripping) used by more than one column.
``high_null``
    A column whose null rate exceeds ``high_null_threshold``.
``type_drift``
    Cells of a non-``string`` column that do not match the column type.

Every anomaly is a dict with ``kind``, ``lines`` (sorted 1-based line
numbers), ``column`` (0-based index, or ``None`` for row-level anomalies),
``name`` and ``message``.  Anomalies are sorted by first line, column and
kind.  The whole report holds only JSON-serializable values and is fully
deterministic.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["DELIMITER_CANDIDATES", "NULL_TOKENS", "classify_value", "profile_csv"]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str | None:
    """Return the kind of a cell, or ``None`` when the cell is null."""
    text = value.strip()
    folded = text.casefold()
    if folded in NULL_TOKENS:
        return None
    if folded in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text) and math.isfinite(float(text)):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    best, best_count = DELIMITER_CANDIDATES[0], 0
    for candidate in DELIMITER_CANDIDATES:
        count = len(next(csv.reader([first_line], delimiter=candidate), []))
        if count > best_count:
            best, best_count = candidate, count
    return best


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for fields in reader:
        if fields:
            records.append((previous_end + 1, fields))
        previous_end = reader.line_num
    return records


def _convert(kind: str, text: str) -> Any:
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "bool":
        return text.casefold() == "true"
    return text


def _column_type(kinds: Counter[str]) -> str:
    merged = Counter(kinds)
    if merged["float"] and merged["int"]:
        merged["float"] += merged.pop("int")
    ranked = merged.most_common()
    if not ranked or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
        return "string"
    return ranked[0][0]


def _matches(kind: str, column_type: str) -> bool:
    return (
        column_type == "string"
        or kind == column_type
        or (kind == "int" and column_type == "float")
    )


def _anomaly(
    kind: str, lines: list[int], column: int | None, name: str | None, message: str
) -> dict[str, Any]:
    return {"kind": kind, "lines": lines, "column": column, "name": name, "message": message}


def _profile_column(
    index: int,
    name: str,
    rows: list[tuple[int, list[str]]],
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cells: list[tuple[int, str, str]] = []
    null_lines: list[int] = []
    for line, fields in rows:
        text = fields[index].strip() if index < len(fields) else ""
        kind = classify_value(text)
        if kind is None:
            null_lines.append(line)
        else:
            cells.append((line, text, kind))

    column_type = _column_type(Counter(kind for _, _, kind in cells))
    matching = [_convert(column_type, text) for _, text, kind in cells if _matches(kind, column_type)]
    drift_lines = [line for line, _, kind in cells if not _matches(kind, column_type)]
    null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0

    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({text for _, text, _ in cells}),
        "min": min(matching) if matching else None,
        "max": max(matching) if matching else None,
    }
    anomalies = []
    if null_rate > high_null_threshold:
        anomalies.append(
            _anomaly(
                "high_null",
                null_lines,
                index,
                name,
                f"column {name!r} null rate {null_rate} exceeds {high_null_threshold}",
            )
        )
    if drift_lines:
        anomalies.append(
            _anomaly(
                "type_drift",
                drift_lines,
                index,
                name,
                f"column {name!r} has {len(drift_lines)} value(s) not of type {column_type}",
            )
        )
    return profile, anomalies


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report has ``dialect``, ``header_line`` (``None`` for empty input),
    ``row_count``, ``columns`` (in header order) and ``anomalies``.
    """
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    (header_line, header), rows = records[0], records[1:]
    names = [name.strip() for name in header]
    anomalies: list[dict[str, Any]] = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                _anomaly(
                    "duplicate_header",
                    [header_line],
                    indexes[0],
                    name,
                    f"header {name!r} appears at columns {indexes}",
                )
            )

    for line, fields in rows:
        if len(fields) != len(names):
            anomalies.append(
                _anomaly(
                    "ragged_row",
                    [line],
                    None,
                    None,
                    f"expected {len(names)} fields, found {len(fields)}",
                )
            )

    columns = []
    for index, name in enumerate(names):
        profile, column_anomalies = _profile_column(index, name, rows, high_null_threshold)
        columns.append(profile)
        anomalies.extend(column_anomalies)

    anomalies.sort(
        key=lambda item: (
            item["lines"][0] if item["lines"] else 0,
            -1 if item["column"] is None else item["column"],
            item["kind"],
        )
    )
    report.update(
        header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies
    )
    return report
