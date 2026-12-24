"""Profile CSV text and detect data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report.  The first non-blank record is the
header; every later non-blank record is a data row.

Dialect
-------
Unless a ``delimiter`` is given, it is sniffed from the text among ``,``,
``;``, tab and ``|``, falling back to ``,``.

Column profiles
---------------
Each cell is stripped and classified as ``null`` (empty or one of
:data:`NULL_TOKENS`, case-insensitive), ``bool`` (``true``/``false``),
``int``, ``float``, ``iso_date`` (``YYYY-MM-DD``) or ``string``.  A column's
type is its most frequent non-null kind, where ``int`` counts as ``float``
once the column holds any float; ties, and columns without values, resolve to
``string``.  Profiles report null count and rate, the number of distinct
non-null values, and ``min``/``max`` over the values that fit the column type
(numbers for ``int``/``float``, ISO strings for ``iso_date``, booleans for
``bool``, lexicographic for ``string``).  Short rows count their missing cells
as nulls; extra cells are ignored.

Issues
------
``ragged_row``
    A data row whose field count differs from the header's.
``duplicate_header``
    A header name (compared after stripping) that repeats an earlier one.
``high_null``
    A column whose null rate exceeds ``null_threshold``; reported at the
    header line.
``type_drift``
    A non-null cell whose kind does not fit its column type.

Every issue is a dict with ``kind``, the 1-based physical ``line`` where the
record starts, the 1-based ``column_index`` and ``column`` name (``None`` for
row-level issues) and a ``message``.  Columns are listed in header order and
issues are sorted by line, column index and kind, so reports are fully
deterministic.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "none", "null"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ISSUE_ORDER = ("ragged_row", "duplicate_header", "high_null", "type_drift")


def classify_value(value: str) -> str:
    """Return the kind of a raw cell: ``null`` or one of :data:`TYPES`."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return "null"
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text) and math.isfinite(float(text)):
        return "float"
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], _CANDIDATE_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    next_line = 1
    for row in reader:
        if row:
            records.append((next_line, row))
        next_line = reader.line_num + 1
    return records


def _column_type(kinds: list[str]) -> str:
    counts = {kind: kinds.count(kind) for kind in TYPES if kind in kinds}
    if "int" in counts and "float" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    best = max(counts.values())
    leaders = [kind for kind, count in counts.items() if count == best]
    return leaders[0] if len(leaders) == 1 else "string"


def _fits(kind: str, column_type: str) -> bool:
    return kind == column_type or column_type == "string" or (kind, column_type) == ("int", "float")


def _convert(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _issue(kind: str, line: int, column_index: int | None, column: str | None, message: str) -> dict:
    return {
        "kind": kind,
        "line": line,
        "column_index": column_index,
        "column": column,
        "message": message,
    }


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report holds the ``dialect``, the ``header_line`` (``None`` for empty
    input), the data ``row_count``, per-column ``columns`` profiles in header
    order and the sorted list of ``issues``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "issues": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    names = [name.strip() for name in header]
    width = len(names)
    issues = []

    first_seen: dict[str, int] = {}
    for index, name in enumerate(names, start=1):
        if name in first_seen:
            issues.append(
                _issue(
                    "duplicate_header",
                    header_line,
                    index,
                    name,
                    f"header {name!r} repeats column {first_seen[name]}",
                )
            )
        else:
            first_seen[name] = index

    for line, row in rows:
        if len(row) != width:
            issues.append(_issue("ragged_row", line, None, None, f"expected {width} fields, found {len(row)}"))

    columns = []
    for index, name in enumerate(names, start=1):
        cells = [(line, row[index - 1].strip() if index <= len(row) else "") for line, row in rows]
        kinds = [classify_value(value) for _, value in cells]
        column_type = _column_type([kind for kind in kinds if kind != "null"])
        null_count = kinds.count("null")
        null_rate = round(null_count / len(rows), 6) if rows else 0.0

        fitting = []
        for (line, value), kind in zip(cells, kinds):
            if kind == "null":
                continue
            if _fits(kind, column_type):
                fitting.append(_convert(value, column_type))
            else:
                issues.append(
                    _issue("type_drift", line, index, name, f"expected {column_type}, found {kind} {value!r}")
                )

        if null_rate > null_threshold:
            issues.append(
                _issue(
                    "high_null",
                    header_line,
                    index,
                    name,
                    f"null rate {null_rate} exceeds threshold {null_threshold}",
                )
            )

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for (_, value), kind in zip(cells, kinds) if kind != "null"}),
                "min": min(fitting) if fitting else None,
                "max": max(fitting) if fitting else None,
            }
        )

    issues.sort(
        key=lambda issue: (
            issue["line"],
            issue["column_index"] or 0,
            _ISSUE_ORDER.index(issue["kind"]),
        )
    )
    report.update(header_line=header_line, row_count=len(rows), columns=columns, issues=issues)
    return report
