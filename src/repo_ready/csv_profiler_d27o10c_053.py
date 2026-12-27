"""Profile CSV text: dialect, per-column schema, and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report:

* ``dialect``: the detected delimiter (the candidate that splits the header
  into the most fields; ties resolve in ``DELIMITER_CANDIDATES`` order), the
  quote character and the 1-based line of the header.
* ``columns``: one profile per header column, in column order, with the
  inferred type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  null count and rate, distinct non-null count and ``min``/``max`` bounds.
* ``anomalies``: ``ragged_row``, ``duplicate_header``, ``high_null`` and
  ``type_drift`` findings, each carrying an exact 1-based ``line`` number and
  sorted by ``(line, column, kind)``.

Type inference: every non-null cell is classified on its own.  The column type
is the type matched by the most cells, where ``int`` cells also count towards
``float``; ties go to the more general type.  Cells whose type does not fit
the column type are reported as ``type_drift``.  Columns without any non-null
cell are typed ``string``.  Bounds are computed over the cells that fit the
column type (ISO dates are reported as ``YYYY-MM-DD`` strings).

Blank lines are skipped.  Cells missing from short (ragged) rows count as
nulls; surplus cells in long rows are ignored.  Line numbers refer to the
physical line on which a record starts, so quoted multi-line fields are
handled correctly.  Results are deterministic for a given input.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = [
    "DEFAULT_NULL_TOKENS",
    "DELIMITER_CANDIDATES",
    "classify_value",
    "profile_csv",
]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

# Ordered from most specific to most general; later entries win ties.
_TYPE_ORDER = ("int", "bool", "iso_date", "float", "string")
_KIND_ORDER = ("duplicate_header", "high_null", "ragged_row", "type_drift")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str, null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS) -> str | None:
    """Return the type name of a single cell, or ``None`` if it is null."""
    text = value.strip()
    if text.lower() in null_tokens:
        return None
    if text.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _fits(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or (cell_type == "int" and column_type == "float")


def _infer_column_type(type_counts: Counter[str]) -> str:
    if not type_counts:
        return "string"

    def score(candidate: str) -> tuple[int, int]:
        matched = sum(n for t, n in type_counts.items() if _fits(t, candidate))
        return matched, _TYPE_ORDER.index(candidate)

    return max(type_counts, key=score)


def _convert(text: str, column_type: str) -> Any:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    if column_type == "iso_date":
        return date.fromisoformat(text)
    return text


def _bound(value: Any) -> Any:
    return value.isoformat() if isinstance(value, date) else value


def _detect_delimiter(header_line: str) -> str:
    def field_count(delimiter: str) -> int:
        return len(next(csv.reader([header_line], delimiter=delimiter), []))

    best = DELIMITER_CANDIDATES[0]
    for candidate in DELIMITER_CANDIDATES[1:]:
        if field_count(candidate) > field_count(best):
            best = candidate
    return best


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row and any(cell.strip() for cell in row):
            records.append((start_line, row))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides detection.  ``null_tokens`` are compared against
    stripped, lower-cased cells.  A column is flagged ``high_null`` when its
    null rate is at least ``high_null_threshold`` and it has data rows.
    """
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    if delimiter is None:
        delimiter = _detect_delimiter(first_line)
    records = _read_records(text, delimiter)
    dialect = {
        "delimiter": delimiter,
        "quotechar": '"',
        "header_line": records[0][0] if records else None,
    }
    if not records:
        return {"dialect": dialect, "row_count": 0, "columns": [], "anomalies": []}

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    anomalies: list[dict[str, Any]] = []

    first_index: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in first_index:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": index,
                    "name": name,
                    "first_column": first_index[name],
                }
            )
        else:
            first_index[name] = index

    for line, cells in rows:
        if len(cells) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "expected_fields": width,
                    "actual_fields": len(cells),
                }
            )

    columns = []
    for index, name in enumerate(header):
        typed_cells: list[tuple[int, str, str]] = []
        null_lines = []
        for line, cells in rows:
            raw = cells[index] if index < len(cells) else ""
            cell_type = classify_value(raw, null_tokens)
            if cell_type is None:
                null_lines.append(line)
            else:
                typed_cells.append((line, raw.strip(), cell_type))

        column_type = _infer_column_type(Counter(t for _, _, t in typed_cells))
        values = []
        for line, value, cell_type in typed_cells:
            if _fits(cell_type, column_type):
                values.append(_convert(value, column_type))
            else:
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": index,
                        "name": name,
                        "expected": column_type,
                        "actual": cell_type,
                        "value": value,
                    }
                )

        null_rate = round(len(null_lines) / len(rows), 4) if rows else 0.0
        if rows and null_rate >= high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "line": header_line,
                    "column": index,
                    "name": name,
                    "null_rate": null_rate,
                    "null_lines": null_lines,
                }
            )

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in typed_cells}),
                "min": _bound(min(values)) if values else None,
                "max": _bound(max(values)) if values else None,
            }
        )

    anomalies.sort(
        key=lambda a: (
            a["line"],
            -1 if a["column"] is None else a["column"],
            _KIND_ORDER.index(a["kind"]),
        )
    )
    return {"dialect": dialect, "row_count": len(rows), "columns": columns, "anomalies": anomalies}
