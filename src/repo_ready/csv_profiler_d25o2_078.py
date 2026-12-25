"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped and never counted as rows.

Dialect
-------
Unless ``delimiter`` is given, it is chosen from ``,``, tab, ``;`` and ``|``
as the candidate that splits the header line into the most fields; ties go
to the earlier candidate.  The quote character is always ``"``.

Column profile
--------------
Each cell is stripped of surrounding whitespace.  A cell whose lower-cased
value is in ``null_values`` is null; a row shorter than the header has null
cells for the missing columns.  Every other cell is classified as:

``int``       optional sign followed by digits, e.g. ``-42``
``float``     decimal or exponent notation with a finite value, e.g. ``1.5e3``
``bool``      ``true`` or ``false`` (case-insensitive)
``iso_date``  a valid calendar date in ``YYYY-MM-DD`` form
``string``    anything else

A column whose non-null cells all share one kind has that type; a mix of only
``int`` and ``float`` is ``float``; any other mix, or a column with no
non-null cells, is ``string``.  ``min`` and ``max`` are numbers for numeric
columns, booleans for ``bool``, ISO strings for ``iso_date`` and
lexicographic strings otherwise; they are ``None`` when there are no
non-null cells.  ``null_rate`` is the share of null cells among data rows,
rounded to six decimals, and ``distinct_count`` counts distinct non-null
stripped values.

Issues
------
``ragged_row``        a data row whose field count differs from the header
``duplicate_header``  a header name used by more than one column
``high_null``         a column whose ``null_rate`` is at least
                      ``high_null_threshold`` (only when there are rows)
``type_drift``        a non-null cell whose kind differs from the column's
                      dominant kind (the most frequent one, ``int`` counting
                      as ``float`` when both occur, ties broken by the type
                      order above)

Every issue has ``kind`` and a 1-based physical ``line``: the line on which
the record starts, so quoted fields spanning lines do not shift later
numbers.  Column-level issues (``duplicate_header`` and ``high_null``) point
at the header line.  Issues are sorted by line, column index and kind.

The report contains only dicts, lists, strings, numbers, booleans and
``None``, so it can be passed to :func:`json.dumps` directly, and identical
input always yields an identical report.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["DEFAULT_NULL_VALUES", "TYPE_ORDER", "profile_csv"]

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
DEFAULT_NULL_VALUES = frozenset({"", "na", "n/a", "null", "none"})

_CANDIDATE_DELIMITERS = (",", "\t", ";", "|")
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
    """Return the kind of a stripped, non-null cell value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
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


def _convert(value: str, column_type: str) -> object:
    """Convert a cell value to the comparable form used for min/max."""
    if column_type in ("int", "float"):
        return int(value) if column_type == "int" else float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    return max(
        _CANDIDATE_DELIMITERS,
        key=lambda d: (
            len(next(csv.reader([first_line], delimiter=d), [])),
            -_CANDIDATE_DELIMITERS.index(d),
        ),
    )


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for fields in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if fields:
            records.append((start, fields))
    return records


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str | None]],
    header_line: int,
    high_null_threshold: float,
) -> tuple[dict, list[dict]]:
    """Profile one column given ``(line, stripped value or None)`` cells."""
    values = [(line, value) for line, value in cells if value is not None]
    kinds = [(line, value, _classify(value)) for line, value in values]
    counts = Counter(kind for _, _, kind in kinds)
    if "int" in counts and "float" in counts:
        counts["float"] += counts.pop("int")

    column_type = next(iter(counts)) if len(counts) == 1 else "string"

    issues = []
    if len(counts) > 1:
        dominant = max(counts, key=lambda k: (counts[k], -TYPE_ORDER.index(k)))
        for line, value, kind in kinds:
            found = "float" if kind == "int" and "float" in counts else kind
            if found != dominant:
                issues.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "column_index": index,
                        "expected": dominant,
                        "found": kind,
                        "value": value,
                    }
                )

    converted = [_convert(value, column_type) for _, value in values]
    null_count = len(cells) - len(values)
    null_rate = round(null_count / len(cells), 6) if cells else 0.0
    if cells and null_rate >= high_null_threshold:
        issues.append(
            {
                "kind": "high_null",
                "line": header_line,
                "column": name,
                "column_index": index,
                "null_rate": null_rate,
            }
        )

    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in values}),
        "min": min(converted) if converted else None,
        "max": max(converted) if converted else None,
    }
    return profile, issues


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_values: frozenset[str] | set[str] = DEFAULT_NULL_VALUES,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The report has ``dialect`` (``delimiter`` and ``quotechar``), ``header``,
    ``row_count``, ``columns`` (one profile per header column, in column
    order) and ``issues``.  ``null_values`` are compared case-insensitively
    with stripped cells.
    """
    delimiter = delimiter or _detect_delimiter(text)
    nulls = {value.lower() for value in null_values}
    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": [],
        "row_count": 0,
        "columns": [],
        "issues": [],
    }
    if not records:
        return report

    (header_line, raw_header), rows = records[0], records[1:]
    header = [name.strip() for name in raw_header]
    issues = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            issues.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "column_index": indexes[1],
                    "column_indexes": indexes,
                }
            )

    for line, fields in rows:
        if len(fields) != len(header):
            issues.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected_fields": len(header),
                    "found_fields": len(fields),
                }
            )

    columns = []
    for index, name in enumerate(header):
        cells: list[tuple[int, str | None]] = []
        for line, fields in rows:
            value = fields[index].strip() if index < len(fields) else None
            if value is not None and value.lower() in nulls:
                value = None
            cells.append((line, value))
        profile, column_issues = _profile_column(
            index, name, cells, header_line, high_null_threshold
        )
        columns.append(profile)
        issues.extend(column_issues)

    issues.sort(key=lambda i: (i["line"], i.get("column_index", -1), i["kind"]))
    report.update(header=header, row_count=len(rows), columns=columns, issues=issues)
    return report
