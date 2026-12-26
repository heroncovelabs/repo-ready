"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report.  The first non-blank row is the header;
blank lines are skipped but still counted, so every reported line number is
the exact 1-based line of the source text on which the row starts (a quoted
field may span several lines).

Dialect
-------
When no ``delimiter`` is given it is sniffed with :class:`csv.Sniffer` among
``,``, ``;``, tab and ``|``; if sniffing fails the delimiter is ``,``.

Schema
------
Cells are stripped of surrounding whitespace.  A cell is null when it is
empty or one of ``na``, ``n/a``, ``null`` or ``none`` (case-insensitive);
cells missing from short rows are null too.  Every other cell is classified
as the first matching kind of ``bool`` (``true``/``false``/``yes``/``no``),
``int``, ``float``, ``iso_date`` (``YYYY-MM-DD``) or ``string``.

A column's type is its dominant kind among non-null cells, where ``int``
cells count as ``float`` once the column holds any ``float`` cell; ties go
to the kind seen first.  A column without non-null cells is ``string``.
``min``/``max`` cover the cells matching the column type: numbers for
``int``/``float``, ISO strings for ``iso_date``, booleans for ``bool`` and
lexicographic strings for ``string``.  ``distinct_count`` counts distinct
non-null cell values and ``null_rate`` is rounded to six decimals.

Anomalies
---------
``duplicate_header``
    A header name used by more than one column (one issue per name).
``ragged_row``
    A data row whose field count differs from the header's.
``type_drift``
    A non-null cell whose kind does not match its column type.
``high_null``
    A column whose null rate is above ``null_threshold``.

Header anomalies come first, then row anomalies ordered by line and column
position, then column anomalies in column order.  Columns are listed in
header order and the output is fully deterministic.
"""

import csv
import io
import re
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_CANDIDATE_DELIMITERS = ",;\t|"
_BOOL_VALUES = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _classify(value: str) -> str:
    """Return the kind of a stripped, non-null cell value."""
    if value.lower() in _BOOL_VALUES:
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


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _convert(value: str, column_type: str) -> object:
    """Return the comparable (and JSON-serializable) form of a cell value."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOL_VALUES[value.lower()]
    return value


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text, delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank row of ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    rows = []
    consumed = 0
    for fields in reader:
        start_line = consumed + 1
        consumed = reader.line_num
        if fields and any(field.strip() for field in fields):
            rows.append((start_line, fields))
    return rows


def _column_type(kinds: list[str]) -> str:
    if not kinds:
        return "string"
    if "float" in kinds:
        kinds = ["float" if kind == "int" else kind for kind in kinds]
    counts: dict[str, int] = {}
    for kind in kinds:
        counts[kind] = counts.get(kind, 0) + 1
    # dicts keep insertion order and max() keeps the first maximum: ties go
    # to the kind seen first.
    return max(counts, key=counts.__getitem__)


def profile_csv(
    text: str, *, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report holds ``dialect``, ``header_line`` (``None`` for empty input),
    ``row_count``, ``columns`` and ``anomalies``; see the module docstring.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text) if text.strip() else ","
    report: dict = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    rows = _read_rows(text, delimiter)
    if not rows:
        return report

    header_line, header = rows[0]
    names = [name.strip() for name in header]
    data = rows[1:]
    width = len(names)
    report["header_line"] = header_line
    report["row_count"] = len(data)

    anomalies = report["anomalies"]
    positions: dict[str, list[int]] = {}
    for position, name in enumerate(names, start=1):
        positions.setdefault(name, []).append(position)
    for name, where in positions.items():
        if len(where) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "positions": where,
                }
            )

    row_anomalies = []
    for line, fields in data:
        if len(fields) != width:
            row_anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected_fields": width,
                    "actual_fields": len(fields),
                }
            )

    column_anomalies = []
    for index, name in enumerate(names):
        position = index + 1
        cells = [
            (line, fields[index].strip() if index < len(fields) else "")
            for line, fields in data
        ]
        values = [(line, value) for line, value in cells if not _is_null(value)]
        kinds = [_classify(value) for _, value in values]
        column_type = _column_type(kinds)

        typed = []
        for (line, value), kind in zip(values, kinds):
            if _matches(kind, column_type):
                typed.append(_convert(value, column_type))
            else:
                row_anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "position": position,
                        "column": name,
                        "value": value,
                        "expected": column_type,
                        "found": kind,
                    }
                )

        null_count = len(cells) - len(values)
        null_rate = round(null_count / len(cells), 6) if cells else 0.0
        report["columns"].append(
            {
                "position": position,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in values}),
                "min": min(typed) if typed else None,
                "max": max(typed) if typed else None,
            }
        )
        if cells and null_rate > null_threshold:
            column_anomalies.append(
                {
                    "kind": "high_null",
                    "line": None,
                    "position": position,
                    "column": name,
                    "null_rate": null_rate,
                }
            )

    # A ragged-row issue has no position and sorts before its line's cells.
    row_anomalies.sort(key=lambda issue: (issue["line"], issue.get("position", 0)))
    anomalies.extend(row_anomalies)
    anomalies.extend(column_anomalies)
    return report
