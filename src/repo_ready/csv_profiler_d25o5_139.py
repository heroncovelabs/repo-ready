"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The delimiter is sniffed from :data:`CANDIDATE_DELIMITERS`
(falling back to ``,``) unless given explicitly.  The first non-blank record is
the header; blank lines are skipped but still counted, so every reported line
number is the exact 1-based physical line on which a record starts.

Each cell is stripped and classified as ``null`` (see :data:`NULL_TOKENS`),
``bool``, ``int``, ``float``, ``iso_date`` (``YYYY-MM-DD``) or ``string``.  A
column's ``type`` is the narrowest type holding every non-null value: a single
kind, ``float`` for a mix of ints and floats, otherwise ``string``.

Anomalies reported:

* ``duplicate_header``: a header name used by more than one column.
* ``ragged_row``: a record whose field count differs from the header's.
  Missing cells count as nulls; extra cells are ignored.
* ``type_drift``: a cell whose kind differs from the column's majority kind
  (ints and floats count as the same numeric kind; ties go to the kind seen
  first).
* ``high_null_column``: a column whose null rate exceeds ``max_null_rate``.

The report contains only JSON-serializable values, lists columns in header
order and orders anomalies deterministically.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "classify_value", "profile_csv"]

CANDIDATE_DELIMITERS = ",;\t|"

# Case-insensitive cell values (after stripping) treated as missing.
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})

# Number of leading characters handed to csv.Sniffer.
SNIFF_CHARS = 65536

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

# Ordering of anomaly kinds that share a line.
_KIND_ORDER = {"duplicate_header": 0, "ragged_row": 1, "type_drift": 2, "high_null_column": 3}


def classify_value(value: str) -> str:
    """Return the kind of a single cell: null, bool, int, float, iso_date or string."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return "null"
    if text.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _family(kind: str) -> str:
    return "numeric" if kind in ("int", "float") else kind


def _convert(text: str, column_type: str) -> Any:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:SNIFF_CHARS], delimiters=CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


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


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    values = [(line, cell.strip(), classify_value(cell)) for line, cell in cells]
    non_null = [(line, text, kind) for line, text, kind in values if kind != "null"]
    null_count = row_count - len(non_null)

    kinds = {kind for _, _, kind in non_null}
    if len(kinds) == 1:
        column_type = kinds.pop()
    elif kinds and kinds <= {"int", "float"}:
        column_type = "float"
    else:
        column_type = "string"

    drift = []
    families = Counter(_family(kind) for _, _, kind in non_null)
    if len(families) > 1:
        first_seen = list(dict.fromkeys(_family(kind) for _, _, kind in non_null))
        majority = max(first_seen, key=lambda fam: (families[fam], -first_seen.index(fam)))
        drift = [
            {
                "kind": "type_drift",
                "line": line,
                "column": name,
                "index": index,
                "expected": majority,
                "actual": kind,
                "value": text,
            }
            for line, text, kind in non_null
            if _family(kind) != majority
        ]

    converted = [_convert(text, column_type) for _, text, _ in non_null]
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 4) if row_count else 0.0,
        "distinct_count": len({text for _, text, _ in non_null}),
        "min": min(converted) if converted else None,
        "max": max(converted) if converted else None,
    }
    return profile, drift


def profile_csv(
    text: str, *, delimiter: str | None = None, max_null_rate: float = 0.5
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text) if text.strip() else ","
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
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
    anomalies: list[dict[str, Any]] = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "column": name, "indexes": indexes}
            )

    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(fields)}
            )

    columns = []
    for index, name in enumerate(header):
        cells = [(line, fields[index] if index < len(fields) else "") for line, fields in rows]
        profile, drift = _profile_column(index, name, cells, len(rows))
        columns.append(profile)
        anomalies.extend(drift)
        if rows and profile["null_rate"] > max_null_rate:
            anomalies.append(
                {
                    "kind": "high_null_column",
                    "line": None,
                    "column": name,
                    "index": index,
                    "null_rate": profile["null_rate"],
                }
            )

    anomalies.sort(
        key=lambda a: (
            a["line"] is None,
            a["line"] or 0,
            _KIND_ORDER[a["kind"]],
            a.get("index", -1),
        )
    )
    report.update(
        header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies
    )
    return report
