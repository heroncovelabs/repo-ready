"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still counted, so every
reported line number is the exact 1-based physical line on which the record
starts (records with quoted newlines span several lines).

Dialect
-------
Unless ``delimiter`` is given, it is chosen among ``,``, ``;``, ``\\t`` and
``|`` as the candidate occurring most often in the first line (ties keep
that order).  The quote character is always ``"``.

Values
------
Cells are stripped of surrounding whitespace.  A cell is null when it is
empty or (case-insensitively) ``na``, ``n/a``, ``null`` or ``none``.  A
non-null cell is classified as the first matching type of:

``int``       optional sign followed by digits, e.g. ``-12``
``float``     a finite decimal or exponent number, e.g. ``3.5`` or ``1e3``
``bool``      ``true`` or ``false`` (case-insensitive)
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

Columns
-------
A column's type is the most common type among its non-null cells, with
``int`` cells counted as ``float`` when the column holds any ``float``
cell; ties are broken in the order above.  A column without non-null cells
is typed ``string``.  ``min`` and ``max`` are computed over the cells that
conform to the column type (``int`` cells conform to ``float``) and are
``None`` when there are none.  ``distinct_count`` counts distinct non-null
cell texts and ``null_rate`` is ``nulls / row_count`` rounded to six places
(``0.0`` without rows).  Cells missing from short rows count as null.

Anomalies
---------
``duplicate_header``  a header name used by more than one column
``ragged_row``        a row whose cell count differs from the header's
``type_drift``        a non-null cell that does not conform to its column type
``high_null``         a column whose ``null_rate`` is at least
                      ``null_rate_threshold`` (only when there are rows)

Every anomaly is a dict carrying ``kind`` and 1-based line numbers
(``line`` or, for ``high_null``, the ``lines`` holding nulls).  Anomalies
are sorted by first line, then column index, then kind.

The report contains only dicts, lists, strings, numbers, booleans and
``None``, so it is JSON-serializable, and it is fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_DELIMITER_CANDIDATES = (",", ";", "\t", "|")
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.casefold() in NULL_TOKENS


def classify_value(value: str) -> str | None:
    """Return the type name of a stripped cell, or ``None`` if it is null."""
    if _is_null(value):
        return None
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.casefold() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type == "int" and column_type == "float")


def _convert(value: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.casefold() == "true"
    return value


def _sniff_delimiter(text: str) -> str:
    first_line = text.splitlines()[0] if text else ""
    return max(_DELIMITER_CANDIDATES, key=first_line.count)


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row:
            records.append((start_line, [cell.strip() for cell in row]))
    return records


def _infer_type(types: list[str]) -> str:
    counts = Counter(types)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return "string"
    return max(TYPES, key=lambda name: (counts[name], -TYPES.index(name)))


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict, list[dict]]:
    """Profile one column from its ``(line, cell)`` pairs."""
    null_lines = [line for line, value in cells if _is_null(value)]
    typed = [(line, value, classify_value(value)) for line, value in cells]
    non_null = [(line, value, kind) for line, value, kind in typed if kind is not None]
    column_type = _infer_type([kind for _, _, kind in non_null])

    conforming = [_convert(value, column_type) for _, value, kind in non_null if _conforms(kind, column_type)]
    drift = [
        {
            "kind": "type_drift",
            "line": line,
            "column": name,
            "index": index,
            "expected": column_type,
            "found": kind,
            "value": value,
        }
        for line, value, kind in non_null
        if not _conforms(kind, column_type)
    ]
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": round(len(null_lines) / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, value, _ in non_null}),
        "min": min(conforming) if conforming else None,
        "max": max(conforming) if conforming else None,
    }
    return profile, drift


def profile_csv(text: str, *, delimiter: str | None = None, null_rate_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report."""
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict = {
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
    anomalies = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "column": name, "index": indexes[0], "positions": indexes}
            )

    for line, cells in rows:
        if len(cells) != width:
            anomalies.append({"kind": "ragged_row", "line": line, "expected": width, "found": len(cells)})

    columns = []
    for index, name in enumerate(header, start=1):
        cells = [(line, row[index - 1] if index <= len(row) else "") for line, row in rows]
        profile, drift = _profile_column(index, name, cells, len(rows))
        columns.append(profile)
        anomalies.extend(drift)
        if profile["null_count"] and profile["null_rate"] >= null_rate_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "lines": [line for line, value in cells if _is_null(value)],
                    "column": name,
                    "index": index,
                    "null_rate": profile["null_rate"],
                }
            )

    anomalies.sort(key=lambda item: (item.get("line") or item["lines"][0], item.get("index", 0), item["kind"]))
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
