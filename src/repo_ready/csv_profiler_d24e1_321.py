"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.

Dialect
-------
Unless a delimiter is given, it is the candidate among ``,``, ``;``, tab and
``|`` that occurs most often in the first non-blank line (ties go to the
earlier candidate; ``,`` when none occurs).  Quoting follows the default
``excel`` dialect.

Schema
------
The first non-blank record is the header; blank lines are skipped.  Cells are
stripped of surrounding whitespace and an empty cell or one of ``NULL``,
``NA`` and ``N/A`` (case-insensitive) is null.  Every other cell is classified
as ``int``, ``float``, ``bool`` (``true``/``false``), ``iso_date``
(``YYYY-MM-DD``) or ``string``.

A column's type is its dominant kind: ``int`` and ``float`` cells count
together as numeric (``float`` if any float cell exists).  Ties go to the
later kind in ``int, float, bool, iso_date, string``; a column without
non-null cells is ``string``.  ``min`` and ``max`` cover the cells matching the
column type; ``distinct_count`` counts distinct non-null cells.  Short rows are
padded with nulls and extra cells are ignored.

Anomalies
---------
``ragged_row``
    A record whose field count differs from the header's.
``duplicate_header``
    A header name used by more than one column.
``high_null``
    A column whose null rate exceeds ``high_null_threshold``.
``type_drift``
    A non-null cell that does not match its column type.

Line numbers are 1-based physical lines where the record starts, so quoted
multi-line fields are handled.  Column positions are 1-based.  Anomalies are
sorted by line (column-level anomalies without a line last), then position
and kind.
"""

import csv
import io
import math
import re
from datetime import date
from typing import Any

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "null", "na", "n/a"})
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str | None:
    """Return the kind of a stripped cell, or ``None`` when it is null."""
    if value.lower() in NULL_TOKENS:
        return None
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        # Overflowing literals such as ``1e999`` would become ``inf``, which is not valid JSON.
        return "float" if math.isfinite(float(value)) else "string"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    counts = [first_line.count(candidate) for candidate in CANDIDATE_DELIMITERS]
    best = max(range(len(counts)), key=lambda i: (counts[i], -i))
    return CANDIDATE_DELIMITERS[best] if counts[best] else ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields:
            records.append((start_line, fields))
    return records


def _column_type(kinds: list[str]) -> str:
    groups = {"numeric": 0, "bool": 0, "iso_date": 0, "string": 0}
    for kind in kinds:
        groups["numeric" if kind in ("int", "float") else kind] += 1
    if not kinds:
        return "string"
    order = list(groups)
    dominant = max(order, key=lambda g: (groups[g], order.index(g)))
    if dominant == "numeric":
        return "float" if "float" in kinds else "int"
    return dominant


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _typed_value(value: str, column_type: str) -> Any:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _profile_column(
    position: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    classified = [(line, value, classify_value(value)) for line, value in cells]
    present = [(line, value, kind) for line, value, kind in classified if kind is not None]
    column_type = _column_type([kind for _, _, kind in present])
    values = [_typed_value(value, column_type) for _, value, kind in present if _conforms(kind, column_type)]
    null_count = row_count - len(present)
    profile = {
        "position": position,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, value, _ in present}),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }
    drift = [
        {
            "kind": "type_drift",
            "line": line,
            "position": position,
            "column": name,
            "expected": column_type,
            "actual": kind,
            "value": value,
        }
        for line, value, kind in present
        if not _conforms(kind, column_type)
    ]
    return profile, drift


def _anomaly_sort_key(anomaly: dict[str, Any]) -> tuple[Any, ...]:
    line = anomaly.get("line")
    return (line is None, line or 0, anomaly.get("position", 0), anomaly["kind"])


def profile_csv(
    text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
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

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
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

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": len(header), "actual": len(fields)}
            )

    columns = []
    for index, name in enumerate(header):
        cells = [(line, fields[index].strip()) for line, fields in rows if index < len(fields)]
        profile, drift = _profile_column(index + 1, name, cells, len(rows))
        columns.append(profile)
        anomalies.extend(drift)
        if rows and profile["null_rate"] > high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "line": None,
                    "position": profile["position"],
                    "column": name,
                    "null_rate": profile["null_rate"],
                }
            )

    report.update(
        header_line=header_line,
        row_count=len(rows),
        columns=columns,
        anomalies=sorted(anomalies, key=_anomaly_sort_key),
    )
    return report
