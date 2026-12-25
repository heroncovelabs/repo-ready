"""Profile the dialect and schema of CSV text and flag data-quality anomalies.

``profile_csv(text)`` is a pure, standard-library analysis: the text is read
with :mod:`csv` only, nothing touches the file system, and the same input
always yields the same report.

Dialect
-------
The delimiter is sniffed from ``,``, ``;``, tab and ``|`` with
:class:`csv.Sniffer`, falling back to ``,`` when sniffing fails.  Pass
``delimiter`` to skip sniffing.

Schema
------
The first non-blank record is the header; header names are stripped of
surrounding whitespace.  Blank lines are skipped.  Cells are stripped before
inference; an empty cell or one of ``null``, ``none``, ``na``, ``n/a``
(case-insensitive) is null.  Every non-null cell is classified as the first
matching type of:

* ``bool`` - ``true`` or ``false`` (case-insensitive);
* ``int`` - optional sign followed by digits;
* ``float`` - a finite decimal or exponent number;
* ``iso_date`` - a valid ``YYYY-MM-DD`` calendar date;
* ``string`` - anything else.

A column containing a ``float`` counts its ``int`` cells as ``float``.  The
column's dominant type is its most frequent cell type (ties go to
``string``, then ``int``, ``float``, ``bool``, ``iso_date``).  The inferred
type is the dominant type when every cell agrees with it and ``string``
otherwise; an all-null column is ``string``.  ``min``/``max`` are computed on
the parsed values for typed columns (dates reported as ISO strings) and
lexicographically on the stripped text for ``string`` columns.

Short rows contribute nulls for their missing cells; extra cells of long
rows are ignored.

Anomalies
---------
Line numbers are 1-based physical lines of the text and refer to the line a
record starts on, so a quoted field spanning lines does not shift them.

* ``duplicate_headers`` - a header name used by more than one column;
* ``ragged_rows`` - a record whose field count differs from the header's;
* ``high_null_columns`` - a column whose null rate is at least
  ``null_threshold`` (default ``0.5``), with the lines of its null cells;
* ``type_drift`` - a cell whose type disagrees with a non-``string``
  dominant column type.

Output
------
A JSON-serializable ``dict``.  Columns appear in header order; anomaly lists
are ordered by column position, then line.

Errors
------
``TypeError`` when ``text`` is not a string.  ``ValueError`` for a
``delimiter`` that is not a single character or a ``null_threshold``
outside ``[0, 1]``.
"""

from __future__ import annotations

import csv
import datetime
import io
import re
from typing import Any

__all__ = ["profile_csv"]

_NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
_SNIFF_DELIMITERS = ",;\t|"
_INT = re.compile(r"[+-]?\d+")
_FLOAT = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_TIE_ORDER = ("string", "int", "float", "bool", "iso_date")


def _is_null(cell: str) -> bool:
    return cell.lower() in _NULL_TOKENS


def _classify(cell: str) -> str:
    if cell.lower() in ("true", "false"):
        return "bool"
    if _INT.fullmatch(cell):
        return "int"
    if _FLOAT.fullmatch(cell):
        return "float"
    if _ISO_DATE.fullmatch(cell):
        try:
            datetime.date.fromisoformat(cell)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _parse(cell: str, kind: str) -> Any:
    if kind == "bool":
        return cell.lower() == "true"
    if kind == "int":
        return int(cell)
    if kind == "float":
        return float(cell)
    if kind == "iso_date":
        return datetime.date.fromisoformat(cell)
    return cell


def _to_json(value: Any) -> Any:
    if isinstance(value, datetime.date):
        return value.isoformat()
    return value


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    start = 1
    for row in reader:
        if row:
            records.append((start, row))
        start = reader.line_num + 1
    return records


def _profile_column(
    position: int,
    name: str,
    cells: list[tuple[int, str]],
    row_count: int,
    null_threshold: float,
    anomalies: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    null_lines = [line for line, cell in cells if _is_null(cell)]
    values = [(line, cell, _classify(cell)) for line, cell in cells if not _is_null(cell)]
    if any(kind == "float" for _, _, kind in values):
        values = [(line, cell, "float" if kind == "int" else kind) for line, cell, kind in values]

    counts: dict[str, int] = {}
    for _, _, kind in values:
        counts[kind] = counts.get(kind, 0) + 1
    dominant = max(_TIE_ORDER, key=lambda kind: (counts.get(kind, 0), -_TIE_ORDER.index(kind)))
    inferred = dominant if len(counts) == 1 else "string"

    if inferred == "string":
        parsed = [cell for _, cell, _ in values]
    else:
        parsed = [_parse(cell, kind) for _, cell, kind in values]

    if dominant != "string":
        for line, cell, kind in values:
            if kind != dominant:
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "position": position,
                        "column": name,
                        "expected": dominant,
                        "actual": kind,
                        "value": cell,
                    }
                )

    null_rate = round(len(null_lines) / row_count, 6) if row_count else 0.0
    if row_count and null_rate >= null_threshold:
        anomalies["high_null_columns"].append(
            {
                "position": position,
                "column": name,
                "null_rate": null_rate,
                "lines": null_lines,
            }
        )

    return {
        "position": position,
        "name": name,
        "type": inferred,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({cell for _, cell, _ in values}),
        "min": _to_json(min(parsed)) if parsed else None,
        "max": _to_json(max(parsed)) if parsed else None,
    }


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Return a deterministic profile and anomaly report for CSV ``text``."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if delimiter is not None and (not isinstance(delimiter, str) or len(delimiter) != 1):
        raise ValueError("delimiter must be a single character")
    if isinstance(null_threshold, bool) or not 0 <= null_threshold <= 1:
        raise ValueError("null_threshold must be between 0 and 1")

    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    anomalies: dict[str, list[dict[str, Any]]] = {
        "duplicate_headers": [],
        "ragged_rows": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    if not records:
        return report

    header_line, header = records[0]
    names = [name.strip() for name in header]
    rows = records[1:]
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    report["column_count"] = len(names)

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(names, start=1):
        positions.setdefault(name, []).append(position)
    for name, found in positions.items():
        if len(found) > 1:
            anomalies["duplicate_headers"].append(
                {"line": header_line, "column": name, "positions": found}
            )

    for line, row in rows:
        if len(row) != len(names):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(names), "actual": len(row)}
            )

    for index, name in enumerate(names):
        cells = [(line, row[index].strip() if index < len(row) else "") for line, row in rows]
        report["columns"].append(
            _profile_column(index + 1, name, cells, len(rows), null_threshold, anomalies)
        )
    return report
