"""Profile CSV text and detect data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The first non-blank record is
the header; blank lines are skipped and never count as rows.

Dialect
-------
Unless ``delimiter`` is given, the delimiter is the candidate from
``CANDIDATE_DELIMITERS`` that splits the first non-blank line into the most
fields (ties go to the earlier candidate, and ``","`` is used when no
candidate splits the line).

Column profiles
---------------
Cells are stripped of surrounding whitespace.  A cell is null when it is
empty or matches one of ``NULL_TOKENS`` (case-insensitive); cells missing
from short rows are null too, and extra cells in long rows are ignored.
Every non-null cell is classified as ``bool`` (``true``/``false``), ``int``,
``float`` (finite decimal or exponent notation), ``iso_date``
(``YYYY-MM-DD``, a valid calendar date) or ``string``.

The column's dominant type is the most frequent cell type, with ``int`` cells
counting towards ``float`` when the column holds both; ties go to the earlier
type in ``TYPES``.  ``int`` cells are compatible with a ``float`` column and
every cell is compatible with a ``string`` column.  The inferred ``type`` is
the dominant type when all cells are compatible with it and ``string``
otherwise; an all-null column is ``string``.  ``min`` and ``max`` are computed
in the inferred type (numbers, booleans, ISO date strings or lexicographic
strings) and are ``None`` for an all-null column.  ``null_rate`` is the share
of null cells over all data rows, rounded to six decimals.

Anomalies
---------
``ragged_rows``
    Data rows whose field count differs from the header's.
``duplicate_headers``
    Header names (compared after stripping) used by more than one column.
``high_null_columns``
    Columns whose ``null_rate`` is at least ``null_threshold``.
``type_drift``
    Cells incompatible with their column's dominant type.

Line numbers are 1-based physical lines where the record starts, so quoted
fields spanning several lines are reported at their first line.  Column
positions are 1-based.  Columns are listed in header order and anomalies by
line, then column, so reports are fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

CANDIDATE_DELIMITERS = (",", "\t", ";", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPES = ("bool", "int", "float", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _classify(value: str) -> str:
    if value.lower() in ("true", "false"):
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


def _compatible(actual: str, expected: str) -> bool:
    return actual == expected or expected == "string" or (actual, expected) == ("int", "float")


def _convert(value: str, kind: str) -> object:
    if kind == "bool":
        return value.lower() == "true"
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    return value


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    best, best_fields = ",", 1
    for candidate in CANDIDATE_DELIMITERS:
        fields = len(next(csv.reader([first_line], delimiter=candidate), []))
        if fields > best_fields:
            best, best_fields = candidate, fields
    return best


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with the 1-based line they start on."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    next_line = 1
    for row in reader:
        if row:
            records.append((next_line, [cell.strip() for cell in row]))
        next_line = reader.line_num + 1
    return records


def _dominant_type(counts: Counter) -> str | None:
    if not counts:
        return None
    merged = Counter(counts)
    if merged["int"] and merged["float"]:
        merged["float"] += merged.pop("int")
    return max(TYPES, key=lambda kind: (merged[kind], -TYPES.index(kind)))


def _profile_column(
    position: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict, list[dict]]:
    values = [(line, value) for line, value in cells if not _is_null(value)]
    kinds = [(line, value, _classify(value)) for line, value in values]
    dominant = _dominant_type(Counter(kind for _, _, kind in kinds))

    drift = [
        {
            "line": line,
            "column": position,
            "name": name,
            "expected": dominant,
            "actual": kind,
            "value": value,
        }
        for line, value, kind in kinds
        if not _compatible(kind, dominant)
    ]
    inferred = dominant if dominant and not drift else "string"

    converted = [_convert(value, inferred) for _, value in values]
    null_count = row_count - len(values)
    profile = {
        "position": position,
        "name": name,
        "type": inferred,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, value in values}),
        "min": min(converted) if converted else None,
        "max": max(converted) if converted else None,
    }
    return profile, drift


def profile_csv(
    text: str, *, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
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
    report.update(header_line=header_line, row_count=len(rows), column_count=len(header))

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "columns": cols}
        for name, cols in positions.items()
        if len(cols) > 1
    ]

    anomalies["ragged_rows"] = [
        {"line": line, "expected": len(header), "actual": len(row)}
        for line, row in rows
        if len(row) != len(header)
    ]

    drift: list[dict] = []
    for index, name in enumerate(header):
        cells = [(line, row[index] if index < len(row) else "") for line, row in rows]
        profile, column_drift = _profile_column(index + 1, name, cells, len(rows))
        report["columns"].append(profile)
        drift.extend(column_drift)
        if rows and profile["null_rate"] >= null_threshold:
            anomalies["high_null_columns"].append(
                {"column": profile["position"], "name": name, "null_rate": profile["null_rate"]}
            )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["column"]))
    return report
