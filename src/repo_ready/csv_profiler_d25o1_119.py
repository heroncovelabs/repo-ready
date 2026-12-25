"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`json`).

:func:`profile_csv` takes CSV text and returns a JSON-serializable dict with:

- ``dialect``: the detected delimiter, quote character and line terminator
  style (``"\\n"``, ``"\\r\\n"`` or ``"\\r"``);
- ``columns``: one entry per header column, in header order, each with
  ``name``, ``index`` (0-based), ``inferred_type`` (``int``, ``float``,
  ``bool``, ``iso_date`` or ``string``), ``null_count``, ``null_rate``,
  ``distinct_count``, ``min`` and ``max`` (``None`` when no value exists);
- ``anomalies``: a list of dicts sorted by ``(line, kind, column)``, each with
  ``kind``, ``line`` (1-based physical line number of the record) and
  ``detail``.  Kinds are ``ragged_row``, ``duplicate_header``,
  ``high_null_column`` (``line`` is the header line, ``column`` is set) and
  ``type_drift`` (a non-empty value that does not match the column's
  inferred type).

Type inference: a column is ``int`` if every non-empty value parses as an
integer, else ``float`` if every value parses as a float, else ``bool`` if
every value is one of ``true/false/yes/no/0/1`` case-insensitively (and not
all integers), else ``iso_date`` if every value is an ISO ``YYYY-MM-DD``
date, else ``string``.  Empty cells are nulls and do not take part in
inference.  A column with no non-empty values is ``string``.

Min and max are computed in the inferred type's order (numeric, date or
lexicographic for strings and booleans).  Type drift is reported against
the inferred type, and a row whose value cannot be cast is reported once per
offending cell.
"""

from __future__ import annotations

import csv
import io
from datetime import date
from typing import Any

__all__ = [
    "ANOMALY_KINDS",
    "HIGH_NULL_THRESHOLD",
    "INFERRED_TYPES",
    "profile_csv",
]

#: Inferred column types, in order of preference.
INFERRED_TYPES = ("int", "float", "bool", "iso_date", "string")

#: Anomaly kinds reported by :func:`profile_csv`.
ANOMALY_KINDS = ("ragged_row", "duplicate_header", "high_null_column", "type_drift")

#: A column whose null rate is strictly greater than this is high-null.
HIGH_NULL_THRESHOLD = 0.5

_BOOL_TOKENS = {"true", "false", "yes", "no", "0", "1"}
_TRUE_TOKENS = {"true", "yes", "1"}


def _parse_int(value: str) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None


def _parse_float(value: str) -> float | None:
    try:
        result = float(value)
    except ValueError:
        return None
    # Reject nan/inf spellings so the output stays finite and comparable.
    if result != result or result in (float("inf"), float("-inf")):
        return None
    return result


def _parse_date(value: str) -> date | None:
    # Only the strict YYYY-MM-DD shape counts as ISO here.
    if len(value) != 10 or value[4] != "-" or value[7] != "-":
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _is_bool(value: str) -> bool:
    return value.lower() in _BOOL_TOKENS


def _to_bool(value: str) -> bool:
    return value.lower() in _TRUE_TOKENS


_CASTERS: dict[str, Any] = {
    "int": _parse_int,
    "float": _parse_float,
    "bool": lambda v: v if _is_bool(v) else None,
    "iso_date": _parse_date,
    "string": lambda v: v,
}


def _detect_dialect(text: str) -> dict[str, str]:
    """Report the delimiter, quote character and newline style of ``text``."""
    # Order matters: "\r\n" contains "\n", so it is tested first.
    if "\r\n" in text:
        newline = "\r\n"
    elif "\n" in text:
        newline = "\n"
    elif "\r" in text:
        newline = "\r"
    else:
        newline = "\n"
    sample = text[:4096]
    try:
        sniffed = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = sniffed.delimiter
        quotechar = sniffed.quotechar
    except csv.Error:
        delimiter = ","
        quotechar = '"'
    return {"delimiter": delimiter, "quotechar": quotechar, "newline": newline}



#: A type is chosen when at least this share of non-null values casts to it.
#: Values that do not cast are reported as ``type_drift``.
DRIFT_THRESHOLD = 0.8


def _records(text: str, dialect: dict[str, str]) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record of ``text``."""
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    records: list[tuple[int, list[str]]] = []
    previous = 0
    for cells in reader:
        # ``line_num`` is the last physical line consumed by this record, so
        # the record starts on the line after the previous record ended.
        start = previous + 1
        previous = reader.line_num
        if cells:
            records.append((start, cells))
    return records


def _choose_type(values: list[str]) -> str:
    """Return the first type that at least ``DRIFT_THRESHOLD`` of values cast to."""
    if not values:
        return "string"
    for type_name in INFERRED_TYPES[:-1]:
        cast = _CASTERS[type_name]
        castable = sum(1 for v in values if cast(v) is not None)
        if castable / len(values) >= DRIFT_THRESHOLD:
            return type_name
    return "string"


def _column_report(
    index: int,
    name: str,
    cells: list[str],
    row_count: int,
    drift_lines: list[tuple[int, int, str]],
) -> dict[str, Any]:
    """Build the report of one column; ``cells`` holds ``(line, value)`` pairs."""
    values = [value for _, value in cells]
    non_null = [value for value in values if value != ""]
    null_count = row_count - len(non_null)
    type_name = _choose_type(non_null)
    if type_name == "string":
        typed = non_null
    else:
        cast = _CASTERS[type_name]
        typed = [cast(v) for v in non_null if cast(v) is not None]
    if typed:
        low, high = min(typed), max(typed)
        if type_name == "iso_date":
            low, high = low.isoformat(), high.isoformat()
    else:
        low = high = None
    for line, value in cells:
        if value != "" and type_name != "string":
            if _CASTERS[type_name](value) is None:
                drift_lines.append((line, index, value))
    return {
        "name": name,
        "index": index,
        "inferred_type": type_name,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 4) if row_count else 0.0,
        "distinct_count": len(set(non_null)),
        "min": low,
        "max": high,
    }




def _anomaly(kind: str, line: int, column: str | None, detail: str) -> dict[str, Any]:
    return {"kind": kind, "line": line, "column": column, "detail": detail}


def profile_csv(text: str) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    An empty input (or one with only blank lines) yields no columns, no rows
    and no anomalies.  Raises :class:`TypeError` when ``text`` is not a
    string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    dialect = _detect_dialect(text)
    records = _records(text, dialect)
    if not records:
        return {
            "dialect": dialect,
            "row_count": 0,
            "columns": [],
            "anomalies": [],
        }

    header_line, header = records[0]
    rows = records[1:]
    anomalies: list[dict[str, Any]] = []

    seen: dict[str, int] = {}
    for name in header:
        seen[name] = seen.get(name, 0) + 1
    for name in header:
        if seen[name] > 1 and name:
            anomalies.append(
                _anomaly(
                    "duplicate_header",
                    header_line,
                    name,
                    f"header name {name!r} appears {seen[name]} times",
                )
            )
    # Report each duplicated name once, not once per occurrence.
    reported: set[str] = set()
    unique: list[dict[str, Any]] = []
    for a in anomalies:
        if a["column"] not in reported:
            reported.add(a["column"])
            unique.append(a)
    anomalies = unique

    for line, cells in rows:
        if len(cells) != len(header):
            anomalies.append(
                _anomaly(
                    "ragged_row",
                    line,
                    None,
                    f"row has {len(cells)} cells, header has {len(header)}",
                )
            )

    drift_lines: list[tuple[int, int, str]] = []
    columns: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        # Missing trailing cells of a short row count as nulls.
        cells = [
            (line, row[index] if index < len(row) else "")
            for line, row in rows
        ]
        column = _column_report(index, name, cells, len(rows), drift_lines)
        columns.append(column)
        if column["null_rate"] > HIGH_NULL_THRESHOLD and rows:
            anomalies.append(
                _anomaly(
                    "high_null_column",
                    header_line,
                    name,
                    f"null rate {column['null_rate']} exceeds {HIGH_NULL_THRESHOLD}",
                )
            )

    for line, index, value in drift_lines:
        anomalies.append(
            _anomaly(
                "type_drift",
                line,
                header[index],
                f"value {value!r} is not {columns[index]['inferred_type']}",
            )
        )

    anomalies.sort(key=lambda a: (a["line"], a["kind"], a["column"] or ""))
    return {
        "dialect": dialect,
        "row_count": len(rows),
        "columns": columns,
        "anomalies": anomalies,
    }
