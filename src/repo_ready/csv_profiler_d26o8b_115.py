"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.

Dialect
-------
Unless a delimiter is given, it is chosen from ``,``, ``;``, tab and ``|``
as the candidate that splits the first non-blank line into the most fields;
ties go to the earlier candidate.  The first non-blank record is the header.
Blank lines are skipped.

Columns
-------
Every non-null cell is classified as ``int``, ``float``, ``bool``
(``true``/``false``, case-insensitive), ``iso_date`` (a valid
``YYYY-MM-DD``) or ``string``.  Cells are stripped before classification and
a cell is null when it is empty or one of :data:`NULL_TOKENS`
(case-insensitive).  Cells missing from short rows count as null.

A column's type is its most frequent kind, where ``int`` cells count towards
``float`` when the column holds any float; ties go to the earlier kind in
:data:`TYPES`.  A column without non-null cells is ``string``.  ``min`` and
``max`` are computed over the cells matching the column type (numerically,
chronologically, ``false < true`` or lexicographically) and are ``None`` when
no cell matches.  ``null_rate`` is rounded to six decimals.

Anomalies
---------
``duplicate_header``
    A header name (after stripping) occurs more than once.
``ragged_row``
    A data row has a different number of fields than the header.
``high_null``
    A column's null rate exceeds ``high_null_threshold``.
``type_drift``
    A non-null cell does not match its column type.

Line numbers are 1-based physical lines of the input; a record spanning
several lines (quoted newlines) is reported at its first line.  Columns keep
header order and anomalies are sorted by line, kind and column position.
"""

import csv
import io
import re
from datetime import date

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
CANDIDATE_DELIMITERS = (",", ";", "\t", "|")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_KIND_ORDER = {
    "duplicate_header": 0,
    "ragged_row": 1,
    "type_drift": 2,
    "high_null": 3,
}


def classify(value: str) -> str:
    """Return the kind of a stripped, non-null cell value."""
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


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _convert(value: str, column_type: str):
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _infer_type(kinds: list[str]) -> str:
    counts = {kind: kinds.count(kind) for kind in TYPES}
    if counts["float"]:
        counts["float"] += counts["int"]
        counts["int"] = 0
    best = max(TYPES, key=lambda kind: (counts[kind], -TYPES.index(kind)))
    return best if counts[best] else "string"


def detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter that splits the first non-blank line most."""
    first = next((line for line in text.splitlines() if line.strip()), "")
    if not first:
        return CANDIDATE_DELIMITERS[0]
    return max(
        CANDIDATE_DELIMITERS,
        key=lambda d: (
            len(next(csv.reader([first], delimiter=d))),
            -CANDIDATE_DELIMITERS.index(d),
        ),
    )


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(first_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        start = previous_line + 1
        previous_line = reader.line_num
        if fields and any(field.strip() for field in fields):
            records.append((start, fields))
    return records


def _profile_column(position: int, name: str, cells: list[tuple[int, str]],
                    row_count: int, high_null_threshold: float) -> tuple[dict, list[dict]]:
    null_lines = [line for line, value in cells if _is_null(value)]
    values = [(line, value) for line, value in cells if not _is_null(value)]
    kinds = [classify(value) for _, value in values]
    column_type = _infer_type(kinds)

    matching = [
        _convert(value, column_type)
        for (_, value), kind in zip(values, kinds)
        if _matches(kind, column_type)
    ]
    null_rate = round(len(null_lines) / row_count, 6) if row_count else 0.0
    profile = {
        "position": position,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in values}),
        "min": min(matching) if matching else None,
        "max": max(matching) if matching else None,
    }

    anomalies = [
        {
            "kind": "type_drift",
            "line": line,
            "position": position,
            "column": name,
            "expected": column_type,
            "actual": kind,
            "value": value,
        }
        for (line, value), kind in zip(values, kinds)
        if not _matches(kind, column_type)
    ]
    if row_count and null_rate > high_null_threshold:
        anomalies.append({
            "kind": "high_null",
            "line": null_lines[0],
            "position": position,
            "column": name,
            "null_rate": null_rate,
            "lines": null_lines,
        })
    return profile, anomalies


def profile_csv(text: str, *, delimiter: str | None = None,
                high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = detect_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies = []

    positions_by_name: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions_by_name.setdefault(name, []).append(position)
    for name, positions in positions_by_name.items():
        if len(positions) > 1:
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "position": positions[0],
                "column": name,
                "positions": positions,
            })

    width = len(header)
    for line, fields in rows:
        if len(fields) != width:
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "position": 0,
                "expected": width,
                "actual": len(fields),
            })

    columns = []
    for index, name in enumerate(header):
        cells = [
            (line, fields[index].strip() if index < len(fields) else "")
            for line, fields in rows
        ]
        profile, column_anomalies = _profile_column(
            index + 1, name, cells, len(rows), high_null_threshold
        )
        columns.append(profile)
        anomalies.extend(column_anomalies)

    anomalies.sort(key=lambda a: (a["line"], _KIND_ORDER[a["kind"]], a["position"]))
    report.update(header=header, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
