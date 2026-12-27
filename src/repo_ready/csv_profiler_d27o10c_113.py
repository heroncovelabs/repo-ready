"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library.  :func:`profile_csv` takes CSV text and returns a
JSON-serializable report with:

- ``dialect``: the delimiter, quote character and line terminator used;
- ``row_count``: number of data rows (the header is not counted);
- ``columns``: one entry per header column, in header order, each with
  ``name``, ``type`` (``int``, ``float``, ``bool``, ``iso_date``,
  ``string``), ``null_count``, ``null_rate``, ``distinct_count``, and
  ``min``/``max`` bounds (``None`` when the column has no non-null values);
- ``issues``: data-quality anomalies, sorted by line then kind, each with
  ``kind``, ``line`` (1-based physical line number) and ``detail``.

Issue kinds:

- ``duplicate_header``: a header name appears more than once;
- ``ragged_row``: a data row has a different number of fields than the header;
- ``type_drift``: a value does not match the type inferred for its column
  from the other values (for example ``"abc"`` in an integer column);
- ``high_null_column``: the null rate of a column reaches the threshold.

Empty cells are nulls.  A column's type is the narrowest type that fits all
of its non-null values, checked in the order bool, int, float, iso_date,
string.  Type drift is reported only for columns whose inferred type is not
``string``; for those, the rows that do not fit the dominant type are
reported, so a single stray value is an anomaly rather than a type change.
"""

from __future__ import annotations

import csv
import io
from datetime import date

__all__ = [
    "ISSUE_KINDS",
    "TYPES",
    "profile_csv",
]

#: Anomaly kinds reported in ``issues``.
ISSUE_KINDS = ("duplicate_header", "ragged_row", "type_drift", "high_null_column")

#: Column types, from narrowest to broadest.
TYPES = ("bool", "int", "float", "iso_date", "string")

_BOOL_VALUES = {"true", "false", "yes", "no", "1", "0"}
_BOOL_TRUE = {"true", "yes", "1"}
_BOOL_FALSE = {"false", "no", "0"}
_DEFAULT_HIGH_NULL = 0.5


def _is_bool(value: str) -> bool:
    return value.lower() in _BOOL_VALUES


def _is_int(value: str) -> bool:
    try:
        int(value)
    except ValueError:
        return False
    return True


def _is_float(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def _is_iso_date(value: str) -> bool:
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


_CHECKS = {
    "bool": _is_bool,
    "int": _is_int,
    "float": _is_float,
    "iso_date": _is_iso_date,
}


def _fits(value: str, column_type: str) -> bool:
    if column_type == "string":
        return True
    return _CHECKS[column_type](value)


#: Share of non-null values that must fit a type for it to be dominant.
DOMINANT_SHARE = 0.75


def _infer_type(values: list[str]) -> str:
    """Return the narrowest type fitting at least ``DOMINANT_SHARE`` of values.

    Returns ``string`` when no non-string type reaches that share.
    """
    if not values:
        return "string"
    for candidate in TYPES[:-1]:
        fitting = sum(_fits(v, candidate) for v in values)
        if fitting == len(values) or fitting / len(values) >= DOMINANT_SHARE:
            return candidate
    return "string"


def _typed_key(value: str, column_type: str) -> object:
    """Return a comparable python value for ``value`` in ``column_type``."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() in _BOOL_TRUE
    if column_type == "iso_date":
        return date.fromisoformat(value)
    return value


def _json_bound(value: object, column_type: str) -> object:
    if column_type == "iso_date":
        return value.isoformat()  # type: ignore[attr-defined]
    if column_type == "bool":
        return bool(value)
    return value


def _validate_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    return text


def _validate_threshold(threshold: object) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("high_null_threshold must be a number")
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1 inclusive")
    return float(threshold)


def _dialect_info(text: str, dialect: csv.Dialect) -> dict[str, str]:
    terminator = "\r\n" if "\r\n" in text else ("\n" if "\n" in text else "")
    return {
        "delimiter": dialect.delimiter,
        "quotechar": dialect.quotechar,
        "lineterminator": terminator,
    }


def _resolve_dialect(text: str, dialect: object) -> csv.Dialect:
    if dialect is None:
        return csv.excel
    if isinstance(dialect, str):
        if len(dialect) != 1:
            raise ValueError("dialect delimiter must be a single character")
        return _delimited(dialect)
    if isinstance(dialect, csv.Dialect) or dialect is csv.excel:
        return dialect  # type: ignore[return-value]
    raise TypeError("dialect must be None, a one-character delimiter, or a csv.Dialect")


def _delimited(delimiter: str) -> csv.Dialect:
    class _Dialect(csv.excel):
        pass

    _Dialect.delimiter = delimiter
    return _Dialect


def profile_csv(
    text: str,
    *,
    dialect: object = None,
    high_null_threshold: float = _DEFAULT_HIGH_NULL,
) -> dict[str, object]:
    """Profile CSV ``text`` and return a deterministic report.

    ``dialect`` may be ``None`` (comma-separated, excel rules), a single
    delimiter character, or a :class:`csv.Dialect`.  ``high_null_threshold``
    is the null rate (0 to 1 inclusive) at or above which a column is flagged.

    Raises :class:`TypeError` for non-string text or wrong argument types and
    :class:`ValueError` for an invalid threshold or delimiter.  Empty text
    yields an empty report with no columns and no rows.
    """
    text = _validate_text(text)
    threshold = _validate_threshold(high_null_threshold)
    resolved = _resolve_dialect(text, dialect)
    info = _dialect_info(text, resolved)

    if not text.strip():
        return {"dialect": info, "row_count": 0, "columns": [], "issues": []}

    reader = csv.reader(io.StringIO(text, newline=""), resolved)
    rows: list[tuple[int, list[str]]] = []
    header: list[str] | None = None
    header_line = 0
    for row in reader:
        line = reader.line_num
        if header is None:
            header = row
            header_line = line
            continue
        if not row:
            continue
        rows.append((line, row))

    if header is None:
        return {"dialect": info, "row_count": 0, "columns": [], "issues": []}

    issues: list[dict[str, object]] = []
    seen: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in seen:
            issues.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "detail": f"header {name!r} repeats column {seen[name] + 1} at column {index + 1}",
                }
            )
        else:
            seen[name] = index

    width = len(header)
    valid_rows: list[tuple[int, list[str]]] = []
    for line, row in rows:
        if len(row) != width:
            issues.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "detail": f"expected {width} fields, found {len(row)}",
                }
            )
        else:
            valid_rows.append((line, row))

    columns: list[dict[str, object]] = []
    for index, name in enumerate(header):
        cells = [(line, row[index]) for line, row in valid_rows]
        non_null = [(line, v) for line, v in cells if v != ""]
        null_count = len(cells) - len(non_null)
        null_rate = round(null_count / len(cells), 6) if cells else 0.0
        column_type = _infer_type([v for _, v in non_null])

        min_value: object = None
        max_value: object = None
        if non_null and column_type != "string":
            fitting = [v for _, v in non_null if _fits(v, column_type)]
            keyed = [_typed_key(v, column_type) for v in fitting]
            if keyed:
                min_value = _json_bound(min(keyed), column_type)
                max_value = _json_bound(max(keyed), column_type)
        elif non_null:
            values = [v for _, v in non_null]
            min_value, max_value = min(values), max(values)


        if column_type != "string":
            for line, value in non_null:
                if not _fits(value, column_type):
                    issues.append(
                        {
                            "kind": "type_drift",
                            "line": line,
                            "detail": f"column {name!r} expected {column_type}, found {value!r}",
                        }
                    )

        if cells and null_rate >= threshold and null_count > 0:
            issues.append(
                {
                    "kind": "high_null_column",
                    "line": header_line,
                    "detail": f"column {name!r} null rate {null_rate:.3f} >= {threshold:.3f}",
                }
            )

        columns.append(
            {
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({v for _, v in non_null}),
                "min": min_value,
                "max": max_value,
            }
        )

    issues.sort(key=lambda i: (i["line"], ISSUE_KINDS.index(str(i["kind"])), str(i["detail"])))
    return {
        "dialect": info,
        "row_count": len(valid_rows),
        "columns": columns,
        "issues": issues,
    }

