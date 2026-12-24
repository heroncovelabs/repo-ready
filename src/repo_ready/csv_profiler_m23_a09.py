"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard library :mod:`csv`
module only.  The first non-blank record is the header; every later
non-blank record is a data row.  Blank lines are skipped but still count
towards line numbers, and every reported line is the 1-based physical line
on which the record starts (a quoted field may span several lines).

Dialect
-------
Unless ``delimiter`` is given, :class:`csv.Sniffer` chooses one of
``,``, ``;``, ``|`` or tab from the start of the text, falling back to ``,``
when it cannot decide.

Values
------
A cell is null when, after stripping whitespace, it is empty or one of
``NA``, ``N/A``, ``NULL`` or ``None`` (case-insensitive).  Cells missing from
a short row are null as well; extra cells in a long row are ignored.  Every
other cell is classified, after stripping, as the first matching kind:

``bool``
    ``true`` or ``false`` (case-insensitive).
``int``
    Optional sign followed by decimal digits.
``float``
    A finite decimal number with a fraction and/or exponent.
``iso_date``
    A valid calendar date written ``YYYY-MM-DD``.
``string``
    Anything else.

Columns
-------
A column's ``type`` is its dominant kind: the most frequent kind among its
non-null cells, where ``int`` cells count as ``float`` once the column holds
any ``float`` cell.  Ties go to the kind listed first above; a column with
no non-null cells is ``string``.  ``min`` and ``max`` are taken over the
cells that conform to the type (``iso_date`` bounds are ISO strings, other
bounds are native JSON values) and are ``None`` when there are none.
``distinct_count`` counts distinct stripped non-null cells and
``null_rate`` is ``null_count / row_count`` rounded to six places.

Anomalies
---------
``ragged_rows``
    Data rows whose field count differs from the header's.
``duplicate_headers``
    Header names used by more than one column, with their 1-based positions.
``high_null_columns``
    Columns whose ``null_rate`` is at least ``high_null_threshold``, with
    the lines of their null cells.
``type_drift``
    Non-null cells whose kind does not conform to their column's type.

The report is a plain dict of JSON-serializable values.  Columns appear in
header order and every anomaly list is sorted by line and then column
position, so the same text always yields the same report.
"""

import csv
import datetime
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["KINDS", "NULL_TOKENS", "profile_csv"]

KINDS = ("bool", "int", "float", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_SNIFF_DELIMITERS = ",;|\t"
_SNIFF_SAMPLE_CHARS = 8192
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+(\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def _kind(value: str) -> str:
    """Classify a stripped, non-null cell as one of :data:`KINDS`."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _convert(value: str, column_type: str) -> Any:
    if column_type == "bool":
        return value.lower() == "true"
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    return value


def _dominant_type(kinds: list[str]) -> str:
    counts = Counter(kinds)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return "string"
    return max(KINDS, key=lambda kind: (counts[kind], -KINDS.index(kind)))


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    end_line = 0
    for fields in reader:
        start_line = end_line + 1
        end_line = reader.line_num
        if fields:
            records.append((start_line, fields))
    return records


def profile_csv(
    text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not records:
        return report

    (header_line, header), rows = records[0], records[1:]
    anomalies = report["anomalies"]
    width = len(header)
    report["row_count"] = len(rows)
    report["column_count"] = width

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    for name, used_at in positions.items():
        if len(used_at) > 1:
            anomalies["duplicate_headers"].append(
                {"line": header_line, "name": name, "positions": used_at}
            )

    for line, fields in rows:
        if len(fields) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected_fields": width, "actual_fields": len(fields)}
            )

    drift = []
    for index, name in enumerate(header):
        null_lines = []
        cells = []
        for line, fields in rows:
            value = fields[index] if index < len(fields) else ""
            if _is_null(value):
                null_lines.append(line)
            else:
                stripped = value.strip()
                cells.append((line, stripped, _kind(stripped)))

        column_type = _dominant_type([kind for _, _, kind in cells])
        bounds = []
        for line, value, kind in cells:
            if _conforms(kind, column_type):
                bounds.append(_convert(value, column_type))
            else:
                drift.append(
                    {
                        "line": line,
                        "position": index + 1,
                        "column": name,
                        "value": value,
                        "expected": column_type,
                        "actual": kind,
                    }
                )

        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        report["columns"].append(
            {
                "position": index + 1,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if rows and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {
                    "position": index + 1,
                    "column": name,
                    "null_rate": null_rate,
                    "null_lines": null_lines,
                }
            )

    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["position"]))
    return report
