"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`).  :func:`profile_csv` takes CSV text and
returns a JSON-serializable report:

- ``dialect``: delimiter, quote character and line terminator detected with
  :class:`csv.Sniffer` (falls back to comma and double quote);
- ``header``: the header names as written (first row);
- ``columns``: one entry per header column, in header order, with an inferred
  ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), the
  ``null_rate``, ``distinct`` count, and ``min``/``max`` bounds of the
  non-null values;
- ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift rows, each with an exact 1-based ``line`` number in the source
  text (the header is line 1; blank lines are counted but produce no row).

Type inference per column tries int, float, bool, iso_date in that order and
picks the first type that at least 80% of the non-null values satisfy
(bool: true/false/yes/no, case-insensitive; numeric 0/1 columns are ints).
Otherwise the column is ``string``; an all-null column is ``string``.  Each
non-null value that does not match the chosen type is a type-drift anomaly.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Iterable
from datetime import date
from typing import Any

__all__ = [
    "ANOMALY_KINDS",
    "COLUMN_TYPES",
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "profile_csv",
    "to_json",
]

#: Column types from most to least specific.
COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")

#: Anomaly kinds reported in ``anomalies``.
ANOMALY_KINDS = ("ragged_row", "duplicate_header", "high_null_column", "type_drift")

#: A column whose null rate is strictly above this fraction is flagged.
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?\d+")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})


def _is_null(value: str) -> bool:
    return value.strip().lower() in _NULL_TOKENS


def _parse_int(value: str) -> int | None:
    text = value.strip()
    if not _INT_RE.fullmatch(text):
        return None
    return int(text)


def _parse_float(value: str) -> float | None:
    text = value.strip()
    try:
        number = float(text)
    except ValueError:
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _parse_bool(value: str) -> bool | None:
    text = value.strip().lower()
    if text in ("true", "yes"):
        return True
    if text in ("false", "no"):
        return False
    return None


def _parse_date(value: str) -> date | None:
    text = value.strip()
    if not _DATE_RE.fullmatch(text):
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


_PARSERS = {
    "int": _parse_int,
    "float": _parse_float,
    "bool": _parse_bool,
    "iso_date": _parse_date,
}


def _sniff_dialect(text: str) -> dict[str, str]:
    """Return delimiter/quotechar/lineterminator; fall back to CSV defaults."""
    delimiter, quotechar = ",", '"'
    sample = text[:4096]
    if sample.strip():
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            delimiter = dialect.delimiter
            quotechar = dialect.quotechar or '"'
        except csv.Error:
            pass
    terminator = "\r\n" if "\r\n" in text else "\n"
    return {
        "delimiter": delimiter,
        "quotechar": quotechar,
        "lineterminator": terminator,
    }


def _scan_rows(text: str, dialect: dict[str, str]) -> list[tuple[int, list[str]]]:
    """Return ``(line_number, cells)`` for every non-blank row.

    Line numbers are the 1-based physical line on which the row starts, so
    the header is line 1 even when quoted fields span several lines.
    """
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    rows: list[tuple[int, list[str]]] = []
    start = 1
    for cells in reader:
        line = start
        consumed = reader.line_num
        start = consumed + 1
        # Only a truly empty line or a whitespace-only line is blank; a line
        # of bare delimiters such as ",," is a row of null cells.
        if not cells or (len(cells) == 1 and not cells[0].strip()):
            continue  # blank line: counted but not a row
        rows.append((line, cells))
    return rows


def _infer_type(values: list[str]) -> str:
    """Return the most specific type that at least 80% of non-null values satisfy.

    Values outside the chosen type are reported as type-drift rows.  The
    integer comparison ``count * 5 >= total * 4`` avoids float rounding.
    """
    present = [v for v in values if not _is_null(v)]
    if not present:
        return "string"
    for name in ("int", "float", "bool", "iso_date"):
        parse = _PARSERS[name]
        matches = sum(parse(v) is not None for v in present)
        if matches * 5 >= len(present) * 4:
            return name
    return "string"


def _column_summary(name: str, values: list[str], column_type: str) -> dict[str, Any]:
    total = len(values)
    present = [v for v in values if not _is_null(v)]
    nulls = total - len(present)
    null_rate = round(nulls / total, 6) if total else 0.0
    if column_type == "string":
        keys = [v.strip() for v in present]
        low = min(keys) if keys else None
        high = max(keys) if keys else None
    else:
        # Values that break the inferred type are drift anomalies and are
        # excluded from the bounds and distinct count.
        parsed = [p for p in (_PARSERS[column_type](v) for v in present) if p is not None]
        if column_type == "iso_date":
            low = min(parsed).isoformat() if parsed else None
            high = max(parsed).isoformat() if parsed else None
        else:
            low = min(parsed) if parsed else None
            high = max(parsed) if parsed else None
        keys = [str(p) for p in parsed]
    return {
        "name": name,
        "type": column_type,
        "count": total,
        "nulls": nulls,
        "null_rate": null_rate,
        "distinct": len(set(keys)),
        "min": low,
        "max": high,
    }


def _type_drift(
    rows: list[tuple[int, list[str]]], index: int, column_type: str
) -> list[dict[str, Any]]:
    """Return one anomaly per row whose value in column ``index`` breaks the type."""
    found = []
    if column_type == "string":
        return found
    parse = _PARSERS[column_type]
    for line, cells in rows:
        value = cells[index] if index < len(cells) else ""
        if _is_null(value):
            continue
        if parse(value) is None:
            found.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": index,
                    "value": value,
                    "expected": column_type,
                }
            )
    return found



def _check_threshold(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"high_null_threshold must be a number, got {value!r}")
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"high_null_threshold must be between 0 and 1, got {value!r}")
    return float(value)


def profile_csv(
    text: str, *, high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    Empty or blank-only text yields an empty header, no columns and no
    anomalies.  Raises :class:`ValueError` when ``text`` is not a string or
    ``high_null_threshold`` is not a number in ``[0, 1]``.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    threshold = _check_threshold(high_null_threshold)

    dialect = _sniff_dialect(text)
    rows = _scan_rows(text, dialect)
    if not rows:
        return {
            "dialect": dialect,
            "header": [],
            "row_count": 0,
            "columns": [],
            "anomalies": [],
        }

    header_line, header = rows[0]
    data = rows[1:]
    width = len(header)
    anomalies: list[dict[str, Any]] = []

    seen: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": index,
                    "name": name,
                    "first_column": seen[name],
                }
            )
        else:
            seen[name] = index

    for line, cells in data:
        if len(cells) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": width,
                    "actual": len(cells),
                }
            )

    columns: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        values = [cells[index] if index < len(cells) else "" for _, cells in data]
        column_type = _infer_type(values)
        summary = _column_summary(name, values, column_type)
        summary["index"] = index
        columns.append(summary)
        if summary["null_rate"] > threshold:
            anomalies.append(
                {
                    "kind": "high_null_column",
                    "line": header_line,
                    "column": index,
                    "name": name,
                    "null_rate": summary["null_rate"],
                    "threshold": threshold,
                }
            )
        anomalies.extend(_type_drift(data, index, column_type))

    anomalies.sort(
        key=lambda a: (
            a["line"],
            ANOMALY_KINDS.index(a["kind"]),
            a.get("column", -1),
        )
    )
    return {
        "dialect": dialect,
        "header": list(header),
        "row_count": len(data),
        "columns": columns,
        "anomalies": anomalies,
    }


def to_json(report: dict[str, Any]) -> str:
    """Serialize a report from :func:`profile_csv` deterministically."""
    return json.dumps(report, indent=2, sort_keys=True)
