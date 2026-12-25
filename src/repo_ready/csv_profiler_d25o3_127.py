"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

Pure standard library (:mod:`csv` for parsing).  :func:`profile_csv` reads
CSV text whose first non-blank record is the header and returns a plain,
JSON-serializable dictionary:

``dialect``
    The ``delimiter`` and ``quotechar`` used.  The delimiter is sniffed from
    ``,``, ``;``, tab and ``|`` unless given explicitly, falling back to
    ``,`` when sniffing fails.
``header_line``
    The 1-based physical line of the header, or ``None`` for empty input.
``row_count`` / ``column_count``
    The number of data records and header columns.  Blank lines are skipped.
``columns``
    One entry per header column, in header order, with its 1-based
    ``position``, ``name``, inferred ``type``, ``null_count``,
    ``null_rate``, ``distinct_count`` and ``min``/``max`` bounds.
``anomalies``
    Findings sorted by line, column position and kind.

Each cell is stripped of surrounding whitespace and classified as null (empty
or one of ``null``, ``none``, ``na``, ``n/a``, case-insensitive), ``bool``
(``true``/``false``), ``int``, ``float`` (finite decimal or exponent
notation), ``iso_date`` (``YYYY-MM-DD`` naming a real date) or ``string``.
Cells missing from a short row count as null; extra cells are ignored.

A column's type is the most common kind among its non-null cells, ties going
to the earlier kind in the order above.  ``int`` cells widen into a ``float``
column and never count as drift there.  A column with no non-null cells is
``string``.  Bounds cover the cells matching the column type: numbers for
``int``/``float``, booleans for ``bool``, ISO strings for ``iso_date`` and
lexicographic strings for ``string``; both are ``None`` without such cells.

Anomaly kinds, every one carrying an exact 1-based physical ``line`` (the
first line of the record, so quoted multi-line fields are handled):

``duplicate_header``
    A header name used more than once, with all its ``positions``.
``high_null_column``
    A column whose null rate is at least ``high_null_threshold``; reported
    on the header line.
``ragged_row``
    A data record whose cell count differs from the header's.
``type_drift``
    A non-null cell whose kind does not fit its column type.
"""

from __future__ import annotations

import csv
import datetime
import io
import re
from collections import Counter
from typing import Any

__all__ = ["KINDS", "NULL_TOKENS", "classify_value", "profile_csv"]

KINDS = ("bool", "int", "float", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})

_BOM = chr(0xFEFF)
_SNIFF_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ANOMALY_ORDER = {
    "duplicate_header": 0,
    "high_null_column": 1,
    "ragged_row": 2,
    "type_drift": 3,
}


def classify_value(value: str) -> str | None:
    """Return the kind of a stripped cell, or ``None`` when it is null."""
    if value.lower() in NULL_TOKENS:
        return None
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:8192], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_line = 0
    while True:
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise ValueError(f"line {previous_line + 1}: {exc}") from exc
        start_line = previous_line + 1
        previous_line = reader.line_num
        if len(row) <= 1 and not "".join(row).strip():
            continue
        records.append((start_line, [cell.strip() for cell in row]))
    return records


def _column_type(kinds: Counter[str]) -> str:
    if not kinds:
        return "string"
    counts = Counter(kinds)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    return max(KINDS, key=lambda kind: (counts[kind], -KINDS.index(kind)))


def _fits(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _bound_value(value: str, column_type: str) -> Any:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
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
    anomalies: list[dict[str, Any]] = []

    positions_by_name: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions_by_name.setdefault(name, []).append(position)
    for name, positions in positions_by_name.items():
        if len(positions) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "position": positions[0],
                    "column": name,
                    "positions": positions,
                }
            )

    for line, cells in rows:
        if len(cells) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": width,
                    "actual": len(cells),
                }
            )

    columns = []
    for index, name in enumerate(header):
        position = index + 1
        cells = [(line, row[index] if index < len(row) else "") for line, row in rows]
        classified = [(line, value, classify_value(value)) for line, value in cells]
        present = [(line, value, kind) for line, value, kind in classified if kind is not None]
        column_type = _column_type(Counter(kind for _, _, kind in present))
        null_count = len(cells) - len(present)
        null_rate = round(null_count / len(cells), 6) if cells else 0.0

        bounds = []
        for line, value, kind in present:
            if _fits(kind, column_type):
                bounds.append(_bound_value(value, column_type))
            else:
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "position": position,
                        "column": name,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )
        if cells and null_rate >= high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null_column",
                    "line": header_line,
                    "position": position,
                    "column": name,
                    "null_rate": null_rate,
                }
            )
        columns.append(
            {
                "position": position,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )

    anomalies.sort(
        key=lambda item: (
            item["line"],
            item.get("position", 0),
            _ANOMALY_ORDER[item["kind"]],
        )
    )
    report.update(
        header_line=header_line,
        row_count=len(rows),
        column_count=width,
        columns=columns,
        anomalies=anomalies,
    )
    return report
