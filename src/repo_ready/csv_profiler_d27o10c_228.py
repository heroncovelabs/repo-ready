"""Profile CSV text: dialect, per-column types/statistics and data-quality issues.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only and returns a JSON-serializable report.

Column types are inferred from the non-null cells of each column:

* ``bool``: ``true``/``false`` (case-insensitive).
* ``int``: optional sign followed by digits.
* ``float``: a decimal or exponent number (``nan``/``inf`` are strings).
* ``iso_date``: ``YYYY-MM-DD`` that is a valid calendar date.
* ``string``: anything else, or a column whose cells mix types.

A cell is null when it is empty after stripping whitespace, or missing because
the row is shorter than the header.

Issues reported (line numbers are 1-based physical source lines):

* ``ragged_rows``: data rows whose cell count differs from the header.
* ``duplicate_headers``: header names that appear more than once.
* ``high_null_columns``: columns whose null rate is above a threshold.
* ``type_drift_rows``: cells whose type differs from the column's dominant
  type (``float`` columns accept ``int`` cells).

Blank lines are ignored. Output is deterministic and sorted by column order.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["profile_csv"]

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_DELIMITERS = ",;\t|"


def _value_type(raw: str) -> str:
    """Return the type name of a stripped, non-empty cell."""
    if raw.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(raw):
        try:
            int(raw)
        except ValueError:  # exceeds the int string conversion limit
            return "string"
        return "int"
    if _FLOAT_RE.fullmatch(raw):
        return "float"
    if _DATE_RE.fullmatch(raw):
        try:
            date.fromisoformat(raw)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(types: list[str]) -> str:
    """Widen the per-cell types of one column to a single column type."""
    if not types:
        return "string"
    distinct = set(types)
    if distinct == {"int", "float"}:
        return "float"
    if len(distinct) == 1:
        return types[0]
    return "string"


def _sniff_delimiter(text: str) -> str:
    """Return the delimiter detected by :class:`csv.Sniffer`, or ``","``."""
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _min_max(col_type: str, raws: list[str]) -> tuple[object, object]:
    """Return the (min, max) bounds of a column's non-null raw values."""
    if not raws or col_type == "bool":
        return None, None
    if col_type == "int":
        nums = [int(r) for r in raws]
    elif col_type == "float":
        nums = [float(r) for r in raws]
    else:  # iso_date (ISO strings order chronologically) and string
        return min(raws), max(raws)
    return min(nums), max(nums)


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header. ``delimiter`` defaults to a
    sniffed choice among ``,;\\t|`` with ``","`` as fallback. Columns whose
    null rate is strictly greater than ``high_null_threshold`` are reported.

    Raises ``ValueError`` for an invalid threshold, a delimiter that is not a
    single character, or malformed CSV (the message gives the line number).
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    if len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    records: list[tuple[int, list[str]]] = []
    while True:
        line = reader.line_num + 1
        try:
            cells = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise ValueError(f"malformed CSV at line {line}: {exc}") from exc
        if cells:  # skip blank lines
            records.append((line, cells))

    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": 0,
        "columns": [],
        "issues": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift_rows": [],
        },
    }
    if not records:
        return report

    header_line, header = records[0]
    data = records[1:]
    ncols = len(header)
    report["row_count"] = len(data)

    nulls = [0] * ncols
    cells_by_col: list[list[tuple[int, str]]] = [[] for _ in range(ncols)]
    for line, cells in data:
        if len(cells) != ncols:
            report["issues"]["ragged_rows"].append(
                {"line": line, "expected": ncols, "actual": len(cells)}
            )
        for i in range(ncols):
            raw = cells[i].strip() if i < len(cells) else ""
            if raw == "":
                nulls[i] += 1
            else:
                cells_by_col[i].append((line, raw))

    row_count = len(data)
    for i, name in enumerate(header):
        entries = cells_by_col[i]
        raws = [raw for _, raw in entries]
        types = [_value_type(raw) for raw in raws]
        col_type = _column_type(types)
        null_rate = round(nulls[i] / row_count, 6) if row_count else 0.0
        low, high = _min_max(col_type, raws)
        report["columns"].append(
            {
                "index": i,
                "name": name,
                "type": col_type,
                "null_count": nulls[i],
                "null_rate": null_rate,
                "distinct_count": len(set(raws)),
                "min": low,
                "max": high,
            }
        )
        if null_rate > high_null_threshold:
            report["issues"]["high_null_columns"].append(
                {"index": i, "name": name, "null_rate": null_rate}
            )
        if types:
            counts = Counter(types)
            dominant = max(counts, key=counts.__getitem__)
            if dominant != "string":
                for (line, raw), t in zip(entries, types):
                    if t != dominant and not (dominant == "float" and t == "int"):
                        report["issues"]["type_drift_rows"].append(
                            {
                                "line": line,
                                "index": i,
                                "column": name,
                                "expected": dominant,
                                "actual": t,
                                "value": raw,
                            }
                        )

    seen: dict[str, list[int]] = {}
    for i, name in enumerate(header):
        seen.setdefault(name, []).append(i)
    for name, indices in seen.items():
        if len(indices) > 1:
            report["issues"]["duplicate_headers"].append(
                {"name": name, "line": header_line, "indices": indices}
            )

    report["issues"]["type_drift_rows"].sort(key=lambda d: (d["line"], d["index"]))
    return report
