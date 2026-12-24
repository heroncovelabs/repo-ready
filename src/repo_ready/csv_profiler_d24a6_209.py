"""Profile CSV text: dialect, column schema and data-quality anomalies.

The first non-blank record is the header.  Every line number is the 1-based
physical line on which a record *starts*, so quoted fields that span several
lines do not shift later numbers.  Blank lines are skipped, except after the
header of a single-column file, where a blank line is a row with a null value.

Dialect
    The quote character is ``"``.  Unless given, the delimiter is chosen from
    :data:`DELIMITERS`: among those that split the header into two or more
    fields, the one with the most data rows matching the header width wins,
    then the widest header, then the order of :data:`DELIMITERS`.  The fallback
    is ``,``.

Values
    A value that is empty or only whitespace is null.  Other values are not
    trimmed.  ``int`` is an optionally signed run of ASCII digits, ``float`` a
    finite decimal or exponent literal, ``bool`` is ``true`` or ``false`` in any
    case, ``iso_date`` a valid ``YYYY-MM-DD`` date and anything else ``string``.

Column types
    A column takes the type held by more than half of its non-null values,
    counting ``int`` and ``float`` together (the column is ``float`` if any of
    them is a float).  Otherwise, or when every value is null, it is ``string``.
    Non-null values that do not fit a non-string column type are *type drift*.

Ragged rows
    A data row whose field count differs from the header's is ragged.  Its
    missing fields count as null and its extra fields are ignored.

Only the Python standard library is used; results are fully deterministic.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["DELIMITERS", "profile_csv"]

DELIMITERS = (",", ";", "\t", "|")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_NUMERIC = frozenset({"int", "float"})


def _classify(value: str) -> tuple[str, object]:
    """Return the type name and parsed form of one non-null value."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool", lowered == "true"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string", value
        return "iso_date", value
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        if not _INT_RE.fullmatch(value):
            return "float", float(value)
        try:
            return "int", int(value)
        except ValueError:  # exceeds the interpreter's integer digit limit
            return "string", value
    return "string", value


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Parse ``text`` into ``(start_line, fields)`` pairs, header first."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records: list[tuple[int, list[str]]] = []
    previous = 0
    try:
        for row in reader:
            line = previous + 1
            previous = reader.line_num
            if row:
                records.append((line, row))
            elif records and len(records[0][1]) == 1:
                records.append((line, [""]))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV at line {reader.line_num}: {exc}") from exc
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the delimiter as described in the module docstring."""
    best = ","
    best_score = (-1, -1)
    for candidate in DELIMITERS:
        try:
            records = _read_records(text, candidate)
        except ValueError:
            continue
        if not records:
            continue
        width = len(records[0][1])
        if width < 2:
            continue
        score = (sum(len(row) == width for _, row in records[1:]), width)
        if score > best_score:
            best, best_score = candidate, score
    return best


def _profile_column(
    position: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict, list[dict]]:
    """Return the profile and type-drift entries of one column."""
    present = [(line, value, *_classify(value)) for line, value in cells if value.strip()]

    counts: dict[str, int] = {}
    for _, _, kind, _ in present:
        group = "numeric" if kind in _NUMERIC else kind
        counts[group] = counts.get(group, 0) + 1
    column_type = "string"
    for group, count in counts.items():
        if count * 2 > len(present):
            column_type = group
    if column_type == "numeric":
        has_float = any(kind == "float" for _, _, kind, _ in present)
        column_type = "float" if has_float else "int"

    bounds: list = []
    drift: list[dict] = []
    for line, value, kind, parsed in present:
        if column_type == "string":
            bounds.append(value)
        elif column_type == "float" and kind in _NUMERIC:
            bounds.append(float(value))
        elif kind == column_type:
            bounds.append(parsed)
        else:
            drift.append(
                {
                    "column": position,
                    "name": name,
                    "line": line,
                    "value": value,
                    "expected_type": column_type,
                    "actual_type": kind,
                }
            )

    null_count = len(cells) - len(present)
    profile = {
        "position": position,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_count / len(cells) if cells else 0.0,
        "distinct_count": len({value for _, value, _, _ in present}),
        "min": min(bounds, default=None),
        "max": max(bounds, default=None),
    }
    return profile, drift


def profile_csv(
    text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and report data-quality anomalies.

    Args:
        text: The CSV document.  Non-``str`` values raise ``TypeError``.
        delimiter: Field delimiter, or ``None`` to detect it.  Other non-``str``
            values raise ``TypeError``; a string that is not one character, or
            is ``"``, CR or LF, raises ``ValueError``.
        high_null_threshold: A column with at least one null is high-null when
            its null rate is greater than or equal to this value.  Must be a
            real number (not ``bool``), else ``TypeError``; must lie in
            ``[0, 1]``, else ``ValueError``.

    Returns:
        A JSON-serializable dict with ``dialect`` (``delimiter``,
        ``quotechar``), ``row_count`` (data rows), ``column_count``,
        ``columns`` (in column order; ``position`` is 1-based,
        ``distinct_count``, ``min`` and ``max`` ignore nulls, and ``min`` and
        ``max`` also ignore drifting values) and ``anomalies``, holding
        ``ragged_rows`` (by line), ``duplicate_headers`` (by first position),
        ``high_null_columns`` (by position) and ``type_drift`` (by column, then
        line).  Empty input yields no columns and no anomalies.

    Raises:
        ValueError: Also raised when :mod:`csv` cannot parse ``text``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be a str, got {type(delimiter).__name__}")
        if len(delimiter) != 1 or delimiter in '"\r\n':
            raise ValueError(f"invalid delimiter: {delimiter!r}")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        kind = type(high_null_threshold).__name__
        raise TypeError(f"high_null_threshold must be a number, got {kind}")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be in [0, 1], got {high_null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    header_line, header = records[0] if records else (1, [])
    rows = records[1:]

    ragged = [
        {"line": line, "expected": len(header), "actual": len(row)}
        for line, row in rows
        if len(row) != len(header)
    ]

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    duplicates = [
        {"name": name, "positions": found, "line": header_line}
        for name, found in positions.items()
        if len(found) > 1
    ]

    columns: list[dict] = []
    high_null: list[dict] = []
    drift: list[dict] = []
    for index, name in enumerate(header):
        cells = [(line, row[index] if index < len(row) else "") for line, row in rows]
        profile, column_drift = _profile_column(index + 1, name, cells)
        columns.append(profile)
        drift.extend(column_drift)
        if profile["null_count"] and profile["null_rate"] >= high_null_threshold:
            high_null.append(
                {"column": index + 1, "name": name, "null_rate": profile["null_rate"]}
            )

    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": len(rows),
        "column_count": len(header),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
