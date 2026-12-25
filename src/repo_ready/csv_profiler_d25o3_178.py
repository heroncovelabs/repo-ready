"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The delimiter is sniffed with :class:`csv.Sniffer` among
:data:`CANDIDATE_DELIMITERS` (falling back to ``","``) unless given
explicitly.  The first non-blank record is the header; blank lines are
skipped.

Every non-null cell (surrounding whitespace stripped) is classified as one of
``bool`` (``true``/``false``, case-insensitive), ``int``, ``float``,
``iso_date`` (``YYYY-MM-DD``, validated as a real calendar date) or
``string``.  A cell is null when it is empty or one of :data:`NULL_TOKENS`
(case-insensitive); cells missing from short rows also count as null.

A column's type is its most common kind, where ``int`` cells count towards
``float`` when the column also holds floats; ties go to the more general kind
(later in :data:`TYPES`).  An all-null column is typed ``string``.  Min/max
bounds cover only cells that match the column type.

Anomalies reported, all with exact 1-based physical line numbers:

* ``duplicate_headers``: header names (case-sensitive) used more than once.
* ``ragged_rows``: records whose field count differs from the header's.
* ``high_null_columns``: columns whose null rate is at least
  ``null_threshold``.
* ``type_drift``: cells whose kind is incompatible with the column type.

The report is a plain dict of JSON-serializable values; columns appear in
header order and every anomaly list is sorted deterministically.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "TYPES", "classify", "profile_csv"]

CANDIDATE_DELIMITERS = ",;\t|"

NULL_TOKENS = frozenset({"na", "n/a", "null", "none"})

# Ordered from most specific to most general; used to break ties.
TYPES = ("bool", "int", "float", "iso_date", "string")

SNIFF_SAMPLE_CHARS = 65536

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value == "" or value.lower() in NULL_TOKENS


def classify(value: str) -> str | None:
    """Return the kind of a stripped cell value, or ``None`` when it is null."""
    if _is_null(value):
        return None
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


def _compatible(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _infer_type(kinds: Counter[str]) -> str:
    if not kinds:
        return "string"
    counts = Counter(kinds)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    return max(counts, key=lambda kind: (counts[kind], TYPES.index(kind)))


def _bound_value(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _sniff_dialect(text: str) -> tuple[str, str, bool]:
    """Return ``(delimiter, quotechar, sniffed)`` for ``text``."""
    try:
        dialect = csv.Sniffer().sniff(text[:SNIFF_SAMPLE_CHARS], delimiters=CANDIDATE_DELIMITERS)
    except csv.Error:
        return ",", '"', False
    return dialect.delimiter, dialect.quotechar or '"', True


def _read_records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter, quotechar=quotechar)
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields:
            records.append((start_line, fields))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter, quotechar, sniffed = _sniff_dialect(text)
    else:
        quotechar, sniffed = '"', False
    records = _read_records(text, delimiter, quotechar)

    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar, "sniffed": sniffed},
        "header_line": None,
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "duplicate_headers": [],
            "ragged_rows": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    width = len(header)
    anomalies = report["anomalies"]
    report.update(header_line=header_line, header=header, row_count=len(rows))

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "positions": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    cells: list[list[tuple[int, str, str | None]]] = [[] for _ in header]
    for line, fields in rows:
        if len(fields) != width:
            anomalies["ragged_rows"].append({"line": line, "expected": width, "actual": len(fields)})
        for index in range(width):
            value = fields[index].strip() if index < len(fields) else ""
            cells[index].append((line, value, classify(value)))

    for index, name in enumerate(header):
        column_cells = cells[index]
        non_null = [(line, value, kind) for line, value, kind in column_cells if kind is not None]
        column_type = _infer_type(Counter(kind for _, _, kind in non_null))
        null_count = len(column_cells) - len(non_null)
        null_rate = round(null_count / len(column_cells), 6) if column_cells else 0.0
        bounds = [
            _bound_value(value, column_type)
            for _, value, kind in non_null
            if _compatible(kind, column_type)
        ]
        report["columns"].append(
            {
                "index": index + 1,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in non_null}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if column_cells and null_rate >= null_threshold:
            anomalies["high_null_columns"].append(
                {
                    "index": index + 1,
                    "name": name,
                    "null_rate": null_rate,
                    "lines": [line for line, _, kind in column_cells if kind is None],
                }
            )
        for line, value, kind in non_null:
            if not _compatible(kind, column_type):
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "index": index + 1,
                        "name": name,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["index"]))
    return report
