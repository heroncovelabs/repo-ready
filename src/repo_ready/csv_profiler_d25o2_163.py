"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The first non-blank record is
the header; blank lines are skipped but still count towards line numbers.

Dialect
-------
Unless ``delimiter`` is given, it is chosen from ``,``, ``;``, tab and ``|``
as the candidate occurring most often in the first non-blank line (ties go to
the earlier candidate; ``,`` when none occurs).  Quoting follows the default
``excel`` dialect.

Column profile
--------------
Cells are stripped of surrounding whitespace.  A cell is null when it
matches one of ``null_tokens`` case-insensitively, or when a short row has no
cell for the column.  Every other cell is classified as ``int``, ``float``,
``bool`` (``true``/``false``), ``iso_date`` (``YYYY-MM-DD``) or ``string``.

A column's type is the most common cell kind, with ``int`` cells counted as
``float`` when the column holds any ``float`` cell; ties go to the earlier
kind in :data:`TYPES`.  A column without non-null cells is ``string``.
``min`` and ``max`` are taken over cells that match the column type (numbers
for ``int``/``float``, booleans for ``bool`` and strings otherwise), or are
``None`` when there are none.  ``distinct`` counts distinct non-null cells and
``null_rate`` is ``nulls / row_count`` rounded to six decimals.

Anomalies
---------
``ragged_row``
    A data row whose cell count differs from the header.
``duplicate_header``
    A header name (after stripping) used by more than one column.
``high_null_column``
    A column whose ``null_rate`` is at least ``high_null_threshold``.  It
    lists every null ``lines`` entry and ``line`` is the first of them.
``type_drift``
    A non-null cell whose kind differs from its column type.

Every anomaly carries a 1-based physical ``line`` (the line a record starts
on, so quoted multi-line cells are handled).  Columns are listed in header
order and anomalies are sorted by line, column index and kind.
"""

import csv
import io
import json
import re
from collections import Counter
from datetime import date

__all__ = [
    "DEFAULT_NULL_TOKENS",
    "DELIMITER_CANDIDATES",
    "TYPES",
    "profile_csv",
    "render_json",
]

TYPES = ("int", "float", "bool", "iso_date", "string")
DELIMITER_CANDIDATES = (",", ";", "\t", "|")
DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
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


def _convert(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    counts = [first_line.count(candidate) for candidate in DELIMITER_CANDIDATES]
    best = max(range(len(counts)), key=lambda i: (counts[i], -i))
    return DELIMITER_CANDIDATES[best] if counts[best] else ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for row in reader:
        if row and any(cell.strip() for cell in row):
            records.append((previous_line + 1, row))
        previous_line = reader.line_num
    return records


def _column_type(kinds: Counter) -> str:
    if not kinds:
        return "string"
    merged = Counter(kinds)
    if merged["float"]:
        merged["float"] += merged.pop("int", 0)
    return max(TYPES, key=lambda t: (merged[t], -TYPES.index(t)))


def _effective_kind(kind: str, column_type: str) -> str:
    return "float" if kind == "int" and column_type == "float" else kind


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic report dict."""
    delimiter = delimiter or _detect_delimiter(text)
    nulls = {token.lower() for token in null_tokens}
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
    names = [name.strip() for name in header]
    anomalies: list[dict] = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "column_index": indexes[0],
                    "column_indexes": indexes,
                }
            )

    for line, row in rows:
        if len(row) != len(header):
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column_index": min(len(row), len(header)),
                    "expected": len(header),
                    "found": len(row),
                }
            )

    columns = []
    for index, name in enumerate(names):
        cells: list[tuple[int, str, str]] = []
        null_lines = []
        for line, row in rows:
            value = row[index].strip() if index < len(row) else ""
            if index >= len(row) or value.lower() in nulls:
                null_lines.append(line)
            else:
                cells.append((line, value, _classify(value)))

        column_type = _column_type(Counter(kind for _, _, kind in cells))
        matching = [
            _convert(value, column_type)
            for _, value, kind in cells
            if _effective_kind(kind, column_type) == column_type
        ]
        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct": len({value for _, value, _ in cells}),
                "min": min(matching) if matching else None,
                "max": max(matching) if matching else None,
            }
        )

        if null_lines and null_rate >= high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null_column",
                    "line": null_lines[0],
                    "column": name,
                    "column_index": index,
                    "null_rate": null_rate,
                    "lines": null_lines,
                }
            )
        for line, value, kind in cells:
            found = _effective_kind(kind, column_type)
            if found != column_type:
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "column_index": index,
                        "expected": column_type,
                        "found": found,
                        "value": value,
                    }
                )

    anomalies.sort(key=lambda a: (a["line"], a["column_index"], a["kind"]))
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report


def render_json(report: dict) -> str:
    """Serialize ``report`` as stable, indented JSON."""
    return json.dumps(report, indent=2, sort_keys=True)
