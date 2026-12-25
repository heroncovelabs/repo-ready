"""Profile CSV text and detect data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report with three parts:

``dialect``
    The field delimiter.  Unless one is given, it is the candidate among
    ``,``, ``;``, tab and ``|`` that splits the first line into the most
    fields; ties go to the earlier candidate.
``columns``
    One profile per header column, in header order: 1-based ``position``,
    ``name``, inferred ``type``, ``null_count``, ``null_rate``,
    ``distinct_count`` and ``min``/``max`` bounds.
``anomalies``
    Duplicate header names, then ragged rows and type-drift cells ordered by
    line and position, then high-null columns in column order.

Values are classified after stripping surrounding whitespace.  A value is
null when it is empty or one of ``na``, ``n/a``, ``null`` or ``none``
(case-insensitive).  Other values are ``int``, ``float``, ``bool``
(``true``/``false``), ``iso_date`` (a valid ``YYYY-MM-DD`` date) or
``string``.  A column's type is its most common value kind, with ``int``
values counted as ``float`` when the column also holds floats; ties go to the
earlier kind in that list.  A column without non-null values has type
``None`` and no bounds.  Every non-null value whose kind does not fit the
column type is reported as ``type_drift``.

Bounds are computed over the values that fit the column type: numbers for
``int``/``float``, booleans for ``bool``, ISO strings for ``iso_date`` and
lexical order for ``string``.  ``distinct_count`` counts distinct non-null
values.  Rows shorter than the header have their missing cells counted as
null; extra cells in longer rows are ignored for profiling.

Line numbers are 1-based physical lines of the input; a record that spans
several lines (quoted newlines) is reported at its first line.  Blank lines
are skipped.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_VALUES", "TYPES", "profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
NULL_VALUES = frozenset({"", "na", "n/a", "null", "none"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str | None:
    """Return the kind of a stripped cell value, or ``None`` for null."""
    if value.lower() in NULL_VALUES:
        return None
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _fits(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _convert(value: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _infer_type(kinds: list[str]) -> str | None:
    counts = Counter(kinds)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    best = None
    for kind in TYPES:
        if counts[kind] and (best is None or counts[kind] > counts[best]):
            best = kind
    return best


def _detect_delimiter(text: str) -> str:
    first_line = text.lstrip("\r\n").splitlines()[0] if text.strip() else ""
    best = CANDIDATE_DELIMITERS[0]
    best_fields = 0
    for candidate in CANDIDATE_DELIMITERS:
        fields = len(next(csv.reader([first_line], delimiter=candidate), []))
        if fields > best_fields:
            best, best_fields = candidate, fields
    return best


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    start = 1
    for fields in reader:
        if fields:
            records.append((start, fields))
        start = reader.line_num + 1
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict:
    """Profile ``text`` and return a deterministic report.

    A column is reported as ``high_null_column`` when its null rate is at
    least ``null_threshold`` and it has at least one data row.
    """
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict = {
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
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    anomalies = []
    positions_by_name: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions_by_name.setdefault(name, []).append(position)
    for name, positions in positions_by_name.items():
        if len(positions) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "positions": positions,
                }
            )

    row_anomalies = []
    for line, fields in rows:
        if len(fields) != width:
            row_anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected_fields": width,
                    "actual_fields": len(fields),
                }
            )

    high_null = []
    for index, name in enumerate(header):
        position = index + 1
        cells = []
        null_lines = []
        for line, fields in rows:
            value = fields[index].strip() if index < len(fields) else ""
            kind = _classify(value)
            if kind is None:
                null_lines.append(line)
            else:
                cells.append((line, value, kind))

        column_type = _infer_type([kind for _, _, kind in cells])
        fitting = []
        for line, value, kind in cells:
            if _fits(kind, column_type):
                fitting.append(_convert(value, column_type))
            else:
                row_anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "position": position,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )

        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        report["columns"].append(
            {
                "position": position,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells}),
                "min": min(fitting) if fitting else None,
                "max": max(fitting) if fitting else None,
            }
        )
        if rows and null_rate >= null_threshold:
            high_null.append(
                {
                    "kind": "high_null_column",
                    "column": name,
                    "position": position,
                    "null_rate": null_rate,
                    "lines": null_lines,
                }
            )

    row_anomalies.sort(key=lambda item: (item["line"], item.get("position", 0)))
    report["anomalies"] = anomalies + row_anomalies + high_null
    return report
