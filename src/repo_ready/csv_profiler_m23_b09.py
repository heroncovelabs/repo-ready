"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

The first non-blank record is the header; every later non-blank record is a
data row.  Blank lines are skipped but still counted, so every reported line
number is the exact 1-based line of the source text on which the record
starts (records with quoted newlines span several lines).

Values are stripped of surrounding whitespace.  A value is null when it is
empty or one of ``NA``, ``N/A``, ``null`` or ``none`` (case-insensitive);
cells missing from short rows are null too.  Each non-null value has one kind:

``int``       optional sign followed by digits, e.g. ``-12``
``float``     decimal or exponent notation, e.g. ``3.5`` or ``1e-3``
``bool``      ``true`` or ``false`` (case-insensitive)
``iso_date``  a valid calendar date in ``YYYY-MM-DD`` form
``string``    anything else

A column's type is the kind that the most non-null values are compatible
with; ``int`` values are also compatible with ``float``.  Ties are resolved in
the order ``int``, ``float``, ``bool``, ``iso_date``, ``string``, and a column
without non-null values is a ``string`` column.  ``min`` and ``max`` are
computed over the compatible values (numbers, booleans, ISO strings or
lexicographic strings) and are ``None`` when there are none.

Anomalies
---------
``ragged_rows``
    Data rows whose cell count differs from the header's.
``duplicate_headers``
    Header names used by more than one column.
``high_null_columns``
    Columns whose null rate is at least ``high_null_threshold``.
``type_drift``
    Non-null cells that are not compatible with their column's type.

Only the Python standard library is used and the report is a plain,
JSON-serializable dict whose column lists follow header order.
"""

import csv
import io
import re
from datetime import date

__all__ = ["NULL_TOKENS", "TYPE_ORDER", "classify_value", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str | None:
    """Return the kind of a stripped cell value, or ``None`` when it is null."""
    if value.lower() in NULL_TOKENS:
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


def _compatible(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _convert(value: str, column_type: str):
    """Return the comparable value used for ``min``/``max`` bounds."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter that occurs most often in the first line."""
    first = next((line for line in text.splitlines() if line.strip()), "")
    counts = [first.count(candidate) for candidate in _CANDIDATE_DELIMITERS]
    best = max(counts, default=0)
    return _CANDIDATE_DELIMITERS[counts.index(best)] if best else ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for cells in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if cells:
            records.append((start_line, cells))
    return records


def _profile_column(index: int, name: str, cells: list[tuple[int, str]], row_count: int, threshold: float):
    """Return ``(profile, drift_anomalies, high_null_anomaly_or_None)`` for one column."""
    null_lines = []
    typed = []
    for line, value in cells:
        kind = classify_value(value)
        if kind is None:
            null_lines.append(line)
        else:
            typed.append((line, value, kind))

    def support(column_type: str) -> int:
        return sum(_compatible(kind, column_type) for _, _, kind in typed)

    column_type = max(TYPE_ORDER, key=lambda kind: (support(kind), -TYPE_ORDER.index(kind))) if typed else "string"

    bounds = [_convert(value, column_type) for _, value, kind in typed if _compatible(kind, column_type)]
    null_rate = round(len(null_lines) / row_count, 4) if row_count else 0.0
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({value for _, value, _ in typed}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    drift = [
        {"line": line, "index": index, "column": name, "expected": column_type, "actual": kind, "value": value}
        for line, value, kind in typed
        if not _compatible(kind, column_type)
    ]
    high_null = None
    if row_count and null_rate >= threshold:
        high_null = {"index": index, "column": name, "null_rate": null_rate, "lines": null_lines}
    return profile, drift, high_null


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and report data-quality anomalies.

    Args:
        text: The CSV document.
        delimiter: Single-character field delimiter.  When ``None`` it is the
            most frequent of ``,``, ``;``, tab and ``|`` in the first
            non-blank line (earlier candidates win ties; ``,`` if none occur).
        high_null_threshold: Null rate in ``[0, 1]`` at or above which a
            column is reported in ``high_null_columns``.

    Returns:
        A dict with ``dialect``, ``header_line`` (``None`` for empty input),
        ``row_count``, ``columns`` (one profile per header column, in header
        order) and ``anomalies`` (``ragged_rows``, ``duplicate_headers``,
        ``high_null_columns`` and ``type_drift`` lists, each in line and then
        column order).
    """
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    elif not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError(f"delimiter must be a single character, got {delimiter!r}")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be between 0 and 1, got {high_null_threshold!r}")

    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": {"ragged_rows": [], "duplicate_headers": [], "high_null_columns": [], "type_drift": []},
    }
    if not records:
        return report

    (header_line, header), rows = records[0], records[1:]
    header = [name.strip() for name in header]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "indexes": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    for line, cells in rows:
        if len(cells) != len(header):
            anomalies["ragged_rows"].append({"line": line, "expected": len(header), "actual": len(cells)})

    drift = []
    for index, name in enumerate(header):
        cells = [(line, cells[index].strip() if index < len(cells) else "") for line, cells in rows]
        profile, column_drift, high_null = _profile_column(index, name, cells, len(rows), high_null_threshold)
        report["columns"].append(profile)
        drift.extend(column_drift)
        if high_null is not None:
            anomalies["high_null_columns"].append(high_null)
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["index"]))
    return report
