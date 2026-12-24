"""Profile CSV text and report data-quality anomalies.

:func:`profile_csv` takes CSV *text* and returns a JSON-serialisable report:

* ``dialect``: the delimiter used (sniffed from ``,``, ``;``, tab and ``|``
  unless given explicitly).
* ``columns``: one entry per header column, in header order, with the inferred
  ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null
  count and rate, distinct non-null value count and ``min``/``max`` bounds.
* ``issues``: ``ragged_row``, ``duplicate_header``, ``type_drift`` and
  ``high_null`` findings.  Findings that point at a record carry a 1-based
  physical ``line`` number, where the record starts.

Rules:

* Cell values are stripped of surrounding whitespace.  An empty cell is null.
* A row shorter than the header is ragged; its missing cells count as null.
  A longer row is ragged; its extra cells are ignored.
* A column whose type is ``string`` has a dominant typed kind when more than
  half of its non-null values share that kind (``int``, ``float``, ``bool`` or
  ``iso_date``).  Values that do not fit that kind are ``type_drift``.
* Blank lines are skipped.  The first non-blank record is the header.

Only the Python standard library is used.  Output is deterministic.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["DEFAULT_DELIMITERS", "profile_csv"]

DEFAULT_DELIMITERS = (",", ";", "\t", "|")

_KIND_ORDER = ("int", "float", "bool", "iso_date")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?([0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)([eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _classify(value: str) -> str:
    """Return the narrowest kind of a non-null, stripped cell value."""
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


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, record)`` pairs for non-blank records."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    out: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            record = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise ValueError(f"malformed CSV near line {start}: {exc}") from exc
        cells = [cell.strip() for cell in record]
        if cells and cells != [""]:
            out.append((start, cells))
    return out


def _sniff_delimiter(text: str) -> str:
    """Pick the candidate delimiter giving the most rows of header width."""
    best, best_score = ",", 0
    for candidate in DEFAULT_DELIMITERS:
        try:
            records = _records(text, candidate)
        except ValueError:
            continue
        if not records:
            continue
        width = len(records[0][1])
        if width < 2:
            continue
        score = sum(1 for _, row in records[1:] if len(row) == width)
        if score > best_score:
            best, best_score = candidate, score
    return best


def _column_type(kinds: set[str]) -> str:
    if not kinds:
        return "string"
    if len(kinds) == 1:
        (only,) = kinds
        return only
    if kinds <= {"int", "float"}:
        return "float"
    return "string"


def _bounds(kind: str, values: list[str]) -> tuple[object, object]:
    if not values or kind == "bool":
        return None, None
    if kind == "int":
        typed: list = [int(v) for v in values]
    elif kind == "float":
        typed = [float(v) for v in values]
    else:
        typed = list(values)
    return min(typed), max(typed)


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serialisable report.

    ``delimiter`` overrides dialect sniffing.  ``high_null_threshold`` is the
    null rate above which a column is reported as ``high_null``.

    Raises ``TypeError`` if ``text`` is not a string and ``ValueError`` for a
    bad delimiter, an out-of-range threshold or malformed CSV.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if delimiter is not None and (not isinstance(delimiter, str) or len(delimiter) != 1):
        raise ValueError("delimiter must be a single character")
    if isinstance(high_null_threshold, bool) or not isinstance(
        high_null_threshold, (int, float)
    ):
        raise TypeError("high_null_threshold must be a number")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    text = text[1:] if text.startswith("\ufeff") else text
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _records(text, delimiter)

    if not records:
        return {
            "dialect": {"delimiter": delimiter},
            "header_line": None,
            "row_count": 0,
            "columns": [],
            "issues": [],
        }

    header_line, header = records[0]
    data = records[1:]
    width = len(header)
    issues: list[dict] = []

    for line, row in data:
        if len(row) != width:
            issues.append(
                {
                    "type": "ragged_row",
                    "line": line,
                    "expected": width,
                    "actual": len(row),
                }
            )

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            issues.append(
                {
                    "type": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "indices": indices,
                }
            )

    columns: list[dict] = []
    row_count = len(data)
    for index, name in enumerate(header):
        cells = [(line, row[index] if index < len(row) else "") for line, row in data]
        present = [(line, value) for line, value in cells if value != ""]
        values = [value for _, value in present]
        kinds = [_classify(value) for value in values]
        column_type = _column_type(set(kinds))
        null_count = row_count - len(values)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0

        if column_type == "string" and values:
            specific = Counter(kind for kind in kinds if kind != "string")
            if specific:
                dominant = max(
                    specific,
                    key=lambda kind: (specific[kind], -_KIND_ORDER.index(kind)),
                )
                if specific[dominant] * 2 > len(values):
                    for (line, value), kind in zip(present, kinds):
                        compatible = kind == dominant or (
                            dominant == "float" and kind == "int"
                        )
                        if not compatible:
                            issues.append(
                                {
                                    "type": "type_drift",
                                    "line": line,
                                    "column": name,
                                    "index": index,
                                    "expected": dominant,
                                    "actual": kind,
                                    "value": value,
                                }
                            )

        minimum, maximum = _bounds(column_type, values)
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len(set(values)),
                "min": minimum,
                "max": maximum,
            }
        )
        if null_rate > high_null_threshold:
            issues.append(
                {
                    "type": "high_null",
                    "column": name,
                    "index": index,
                    "null_rate": null_rate,
                }
            )

    issues.sort(key=lambda issue: issue.get("line", 0))
    return {
        "dialect": {"delimiter": delimiter},
        "header_line": header_line,
        "row_count": row_count,
        "columns": columns,
        "issues": issues,
    }
