"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The delimiter is sniffed from ``,``, ``;``, tab and ``|``
(falling back to ``,``) unless one is given explicitly.  The first non-blank
row is the header; blank lines are skipped and never counted as data rows.

Value kinds
-----------
Each cell is stripped of surrounding whitespace and classified as:

``null``
    Empty, or one of ``na``, ``n/a``, ``null``, ``none`` (case-insensitive).
``bool``
    ``true`` or ``false`` (case-insensitive).
``int``
    Optional sign followed by digits.
``float``
    A finite decimal or exponent number that is not an ``int``.
``iso_date``
    A valid calendar date in ``YYYY-MM-DD`` form.
``string``
    Anything else.

A column's type is the kind covering more than half of its non-null values,
where ``int`` values count as ``float`` once the column holds any ``float``;
otherwise (or when it has no non-null values) the column is ``string``.
``min`` and ``max`` are taken over the values that conform to the column
type (``int`` and ``float`` numerically, dates and strings lexically, bools
with ``false < true``) and are ``None`` when there are none.  Cells missing
from short rows count as nulls; extra cells in long rows are ignored.

Anomalies
---------
``ragged_row``
    A data row whose cell count differs from the header's.
``duplicate_header``
    A header name used by more than one column (reported once per name).
``high_null``
    A column whose null rate exceeds ``null_threshold``; ``null_lines``
    lists the lines of its null cells.
``type_drift``
    A non-null cell that does not conform to a non-``string`` column type.

Every anomaly carries the exact 1-based physical ``line`` where its row
starts (the header line for ``duplicate_header`` and ``high_null``).
Anomalies are sorted by line, then column index, then kind.  The report
holds only plain dicts, lists, strings, numbers, bools and ``None``, so it is
JSON-serializable and identical for identical input.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "classify_value", "profile_csv"]

CANDIDATE_DELIMITERS = ",;\t|"
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_SAMPLE_CHARS = 65536
_KIND_ORDER = ("ragged_row", "duplicate_header", "high_null", "type_drift")


def classify_value(value: str) -> str:
    """Return the kind of a single cell: ``null`` or one of the column types."""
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
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or column_type == "string" or (kind, column_type) == ("int", "float")


def _bound_key(text: str, column_type: str) -> object:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _infer_type(kinds: list[str]) -> str:
    counts: dict[str, int] = {}
    for kind in kinds:
        counts[kind] = counts.get(kind, 0) + 1
    if "float" in counts:
        counts["float"] += counts.pop("int", 0)
    for kind, count in counts.items():
        if count * 2 > len(kinds):
            return kind
    return "string"


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=CANDIDATE_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank row."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    rows = []
    previous_line = 0
    for cells in reader:
        if cells:
            rows.append((previous_line + 1, cells))
        previous_line = reader.line_num
    return rows


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]], null_threshold: float, header_line: int
) -> tuple[dict, list[dict]]:
    values = [(line, cell.strip(), classify_value(cell)) for line, cell in cells]
    present = [(line, text, kind) for line, text, kind in values if kind != "null"]
    null_lines = [line for line, _, kind in values if kind == "null"]
    column_type = _infer_type([kind for _, _, kind in present])
    conforming = [text for _, text, kind in present if _conforms(kind, column_type)]
    bounds = sorted(_bound_key(text, column_type) for text in conforming)
    null_rate = round(len(null_lines) / len(values), 6) if values else 0.0

    anomalies = []
    if values and null_rate > null_threshold:
        anomalies.append(
            {
                "kind": "high_null",
                "line": header_line,
                "column": name,
                "index": index,
                "null_rate": null_rate,
                "null_lines": null_lines,
            }
        )
    for line, text, kind in present:
        if not _conforms(kind, column_type):
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "index": index,
                    "expected": column_type,
                    "found": kind,
                    "value": text,
                }
            )
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({text for _, text, _ in present}),
        "min": bounds[0] if bounds else None,
        "max": bounds[-1] if bounds else None,
    }
    return profile, anomalies


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The report has ``dialect`` (``delimiter``, ``quotechar``, ``header_line``),
    ``row_count``, ``columns`` in header order and sorted ``anomalies``.
    Input without any non-blank row yields no columns and ``header_line`` of
    ``None``.
    """
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    rows = _read_rows(text, delimiter)
    dialect = {"delimiter": delimiter, "quotechar": '"', "header_line": None}
    if not rows:
        return {"dialect": dialect, "row_count": 0, "columns": [], "anomalies": []}

    header_line, header = rows[0]
    data = rows[1:]
    names = [name.strip() for name in header]
    dialect["header_line"] = header_line

    anomalies = []
    seen: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        seen.setdefault(name, []).append(index)
    for name, indexes in seen.items():
        if len(indexes) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "column": name, "index": indexes[0], "indexes": indexes}
            )
    for line, cells in data:
        if len(cells) != len(names):
            anomalies.append({"kind": "ragged_row", "line": line, "index": None, "expected": len(names), "found": len(cells)})

    columns = []
    for index, name in enumerate(names):
        cells = [(line, row[index] if index < len(row) else "") for line, row in data]
        profile, column_anomalies = _profile_column(index, name, cells, null_threshold, header_line)
        columns.append(profile)
        anomalies.extend(column_anomalies)

    anomalies.sort(key=lambda a: (a["line"], -1 if a["index"] is None else a["index"], _KIND_ORDER.index(a["kind"])))
    return {"dialect": dialect, "row_count": len(data), "columns": columns, "anomalies": anomalies}
