"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
first non-blank record is the header; every later non-blank record is a data
row.  Blank (or whitespace-only) lines are skipped but still count towards
line numbers, and a record whose quoted field spans several physical lines is
reported at the line where it starts.  All line numbers are 1-based.

Dialect
-------
Unless ``delimiter`` is given, it is chosen from ``,``, ``;``, tab and ``|``
as the candidate occurring most often in the header line outside double
quotes; ties go to the earlier candidate and ``,`` is used if none occurs.

Column profiles
---------------
Cells are stripped of surrounding whitespace.  Empty cells, the tokens in
:data:`NULL_TOKENS` (case-insensitive) and cells missing from short rows are
nulls.  Each non-null cell is classified as ``int``, ``float``, ``bool``
(``true``/``false``), ``iso_date`` (a valid ``YYYY-MM-DD``) or ``string``.

A column's ``type`` is its most common kind, where ``int`` cells count as
``float`` once any ``float`` cell is present; ties go to the earlier kind in
:data:`TYPES`.  A column without non-null cells has type ``None``.  ``min``
and ``max`` are taken over the cells matching the type (numbers for numeric
types, ISO strings for dates, ``False``/``True`` for booleans, code point
order for strings).  ``null_rate`` is rounded to six decimals and
``distinct_count`` counts distinct non-null cell texts.

Anomalies
---------
``ragged_row``
    A data row whose cell count differs from the header's.  Extra cells are
    ignored for profiling.
``duplicate_header``
    A header name used by more than one column (reported once per name).
``high_null``
    A column whose null rate exceeds ``null_threshold``.
``type_drift``
    A non-null cell that does not match its column's type.

Anomalies are sorted by line (``high_null`` has none and sorts first), column
index and kind.  The report holds only plain dicts, lists, strings, numbers,
booleans and ``None``, so it is JSON-serializable and fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
CANDIDATE_DELIMITERS = (",", ";", "\t", "|")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_QUOTED_RE = re.compile(r'"[^"]*"')


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _classify(value: str) -> str:
    """Return the kind of a stripped, non-null cell."""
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


def _convert(value: str, kind: str) -> object:
    """Return the comparable (and JSON-friendly) form of a cell of ``kind``."""
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return value.lower() == "true"
    return value


def _sniff_delimiter(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            unquoted = _QUOTED_RE.sub("", line)
            counts = [unquoted.count(d) for d in CANDIDATE_DELIMITERS]
            best = max(counts)
            return CANDIDATE_DELIMITERS[counts.index(best)] if best else ","
    return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, stripped_cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for row in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if len(row) > 1 or (row and row[0].strip()):
            records.append((start, [cell.strip() for cell in row]))
    return records


def _is_compatible(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _column_type(kinds: list[str]) -> str | None:
    counts = Counter(kinds)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return None
    return max(TYPES, key=lambda kind: (counts[kind], -TYPES.index(kind)))


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report has ``dialect``, ``header_line``, ``row_count``, ``columns``
    (one profile per header column, in column order) and ``anomalies``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    records = _read_records(text, delimiter)
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    anomalies = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "index": indexes[0],
                    "column": name,
                    "indexes": indexes,
                }
            )

    for line, cells in rows:
        if len(cells) != len(header):
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": len(header),
                    "actual": len(cells),
                }
            )

    columns = []
    for index, name in enumerate(header):
        cells = [(line, row[index] if index < len(row) else "") for line, row in rows]
        present = [(line, value) for line, value in cells if not _is_null(value)]
        kinds = [_classify(value) for _, value in present]
        column_type = _column_type(kinds)
        null_rate = round((len(cells) - len(present)) / len(cells), 6) if cells else 0.0

        matching = []
        for (line, value), kind in zip(present, kinds):
            if _is_compatible(kind, column_type):
                matching.append(_convert(value, column_type))
            else:
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "index": index,
                        "column": name,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )
        if null_rate > null_threshold:
            anomalies.append(
                {"kind": "high_null", "index": index, "column": name, "null_rate": null_rate}
            )

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in present}),
                "min": min(matching) if matching else None,
                "max": max(matching) if matching else None,
            }
        )

    anomalies.sort(key=lambda a: (a.get("line", 0), a.get("index", -1), a["kind"]))
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
