"""Profile CSV text: infer dialect and column schema, and flag data anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.

Dialect
-------
Unless a delimiter is given, it is chosen from ``,``, tab, ``;`` and ``|`` as
the one that splits the header record into the most fields; ties go to the
earlier candidate.  The quote character is always ``"``.

Schema
------
The first non-blank record is the header.  Every other non-blank record is a
data row.  Each cell is stripped and classified as one of ``int``, ``float``,
``bool`` (``true``/``false``), ``iso_date`` (a valid ``YYYY-MM-DD``) or
``string``; empty cells and the tokens ``null``, ``none``, ``na`` and ``n/a``
(case-insensitive) are nulls.  Cells missing from short rows count as nulls
and extra cells in long rows are ignored.

A column's type is its most common non-null kind, with ``int`` cells counted
as ``float`` when the column holds any floats; ties go to the earlier kind in
:data:`TYPE_ORDER`.  A column with no non-null cells is ``string``.  ``min``
and ``max`` are taken over the cells that conform to the column type.

Anomalies
---------
``duplicate_header``
    A header name (compared after stripping) used by more than one column;
    one issue per repeated column, on the header line.
``ragged_row``
    A data row whose field count differs from the header's.
``high_null``
    A column whose null rate is at least ``null_threshold``; reported on the
    header line.
``type_drift``
    A non-null cell whose kind does not conform to its column type.

Every anomaly has ``kind``, 1-based physical ``line`` (the first line of the
record, so quoted multi-line fields are handled), 1-based ``column`` position
or ``None``, and ``message``.  Anomalies are sorted by line, column and kind;
columns are listed in header order.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "TYPE_ORDER", "profile_csv"]

CANDIDATE_DELIMITERS = (",", "\t", ";", "|")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_KIND_ORDER = ("duplicate_header", "high_null", "ragged_row", "type_drift")
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str | None:
    """Return the kind of a stripped cell, or ``None`` if it is null."""
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _parse(kind: str, value: str) -> int | float | bool | str:
    """Convert a cell of a known kind into a comparable JSON value."""
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return value.lower() == "true"
    return value


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _infer_type(kinds: list[str]) -> str:
    counts = Counter(kinds)
    if "float" in counts:
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return "string"
    return max(TYPE_ORDER, key=lambda t: (counts[t], -TYPE_ORDER.index(t)))


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with their first physical line."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields:
            records.append((start_line, fields))
    return records


def _sniff_delimiter(text: str) -> str:
    def header_width(delimiter: str) -> int:
        records = _read_records(text, delimiter)
        return len(records[0][1]) if records else 0

    return max(
        CANDIDATE_DELIMITERS,
        key=lambda d: (header_width(d), -CANDIDATE_DELIMITERS.index(d)),
    )


def _anomaly(kind: str, line: int, column: int | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "message": message}


def _profile_column(
    position: int,
    name: str,
    cells: list[tuple[int, str]],
    row_count: int,
) -> tuple[dict, list[dict]]:
    """Profile one column from ``(line, raw cell)`` pairs of its rows."""
    classified = []
    for line, raw in cells:
        value = raw.strip()
        kind = _classify(value)
        if kind is not None:
            classified.append((line, kind, value))
    column_type = _infer_type([kind for _, kind, _ in classified])

    drift = []
    conforming = []
    for line, kind, value in classified:
        if _conforms(kind, column_type):
            conforming.append(_parse(column_type, value))
        else:
            drift.append(
                _anomaly(
                    "type_drift",
                    line,
                    position,
                    f"column {name!r} expected {column_type}, found {kind} {value!r}",
                )
            )

    null_count = row_count - len(classified)
    report = {
        "position": position,
        "name": name,
        "type": column_type,
        "count": row_count,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, _, value in classified}),
        "min": min(conforming) if conforming else None,
        "max": max(conforming) if conforming else None,
    }
    return report, drift


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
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
    names = [name.strip() for name in header]
    anomalies = []

    name_counts = Counter(names)
    for position, name in enumerate(names, start=1):
        if name_counts[name] > 1:
            anomalies.append(
                _anomaly(
                    "duplicate_header",
                    header_line,
                    position,
                    f"header {name!r} appears {name_counts[name]} times",
                )
            )

    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(
                _anomaly(
                    "ragged_row",
                    line,
                    None,
                    f"expected {width} fields, found {len(fields)}",
                )
            )

    columns = []
    for index, name in enumerate(names):
        cells = [(line, fields[index] if index < len(fields) else "") for line, fields in rows]
        column, drift = _profile_column(index + 1, name, cells, len(rows))
        columns.append(column)
        anomalies.extend(drift)
        if rows and column["null_rate"] >= null_threshold:
            anomalies.append(
                _anomaly(
                    "high_null",
                    header_line,
                    index + 1,
                    f"column {name!r} null rate {column['null_rate']} >= {null_threshold}",
                )
            )

    anomalies.sort(
        key=lambda a: (a["line"], a["column"] or 0, _KIND_ORDER.index(a["kind"]))
    )
    report.update(
        header_line=header_line,
        row_count=len(rows),
        columns=columns,
        anomalies=anomalies,
    )
    return report
