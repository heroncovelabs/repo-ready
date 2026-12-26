"""Profile the dialect, schema and data quality of CSV text.

:func:`profile_csv` parses CSV text with :mod:`csv` and returns a
JSON-serializable report.  The first non-blank record is the header; blank
lines are skipped.  Line numbers are 1-based physical lines of the input and
name the line on which a record starts, so multi-line quoted fields are
counted correctly.  Malformed quoting (an unterminated quoted field, or text
after a closing quote) raises ``ValueError``.

Dialect
-------
The quote character is always ``"``.  Unless a delimiter is given, it is chosen
from :data:`CANDIDATE_DELIMITERS`: the one that splits the header into at least
two fields and gives the largest share of records matching the header width,
then the widest header, then the earliest candidate.  The fallback is ``,``.
``line_terminator`` is the first line break in the text, or ``None``.

Values and types
----------------
Only the empty string is null.  Other values are classified, without trimming,
as ``int`` (ASCII digits with an optional sign), ``float`` (finite decimal or
exponent notation), ``bool`` (``true`` or ``false`` in any case), ``iso_date``
(a valid ``YYYY-MM-DD`` date) or ``string``.  Numbers too large for a finite
float are strings.

A column whose values share one type has that type; ``int`` mixed with
``float`` is ``float``; any other mixture, or a column with no values, is
``string``.  ``min`` and ``max`` are numeric for ``int`` and ``float``,
chronological for ``iso_date``, lexicographic for ``string`` and ``None`` for
``bool`` and for columns with no values.  ``distinct_count`` counts distinct
non-null raw strings.

Anomalies
---------
``ragged_rows``
    Records whose field count differs from the header's.  In column statistics
    their missing fields count as null and their extra fields are ignored.
``duplicate_headers``
    Header names (compared exactly) used by more than one column.
``high_null_columns``
    Columns whose null rate is at least ``high_null_threshold``.
``type_drift``
    Values that differ from their column's dominant type: the most frequent
    type, with ``int`` and ``float`` counted together as ``float`` when both
    occur.  A tie goes to the type seen first.

Columns are listed and identified by 1-based position, in header order.
``type_drift`` is sorted by column then line, ``ragged_rows`` by line.

Only the Python standard library is used; results are fully deterministic.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")

_INT = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_LINE_BREAK = re.compile(r"\r\n|\r|\n")


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record in ``text``."""
    # strict: an unterminated quote must not silently swallow the following rows.
    source = io.StringIO(text, newline="")
    reader = csv.reader(source, delimiter=delimiter, quotechar='"', strict=True)
    records = []
    line = 1
    try:
        for fields in reader:
            if fields:
                records.append((line, fields))
            line = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"malformed CSV at line {line}: {exc}") from exc
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter that splits ``text`` most consistently."""
    best = ","
    best_score = (0.0, 0)
    for candidate in CANDIDATE_DELIMITERS:
        try:
            records = _read_records(text, candidate)
        except ValueError:
            continue
        if not records or len(records[0][1]) < 2:
            continue
        width = len(records[0][1])
        matching = sum(len(fields) == width for _, fields in records)
        score = (matching / len(records), width)
        if score > best_score:
            best, best_score = candidate, score
    return best


def _classify(value: str) -> str:
    """Return the type name of one non-null field."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _FLOAT.fullmatch(value) and math.isfinite(float(value)):
        return "int" if _INT.fullmatch(value) else "float"
    if _ISO_DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _to_int(value: str) -> int:
    """Convert an ``int`` field, however many leading zeros it has.

    Zeros are dropped first because they count towards Python's limit on the
    number of digits :class:`int` will convert.
    """
    magnitude = int(value.lstrip("+-").lstrip("0") or "0")
    return -magnitude if value.startswith("-") else magnitude


def _bounds(kind: str, values: list[str]) -> tuple:
    """Return ``(min, max)`` of the non-null ``values`` of a ``kind`` column."""
    if not values or kind == "bool":
        return None, None
    convert = {"int": _to_int, "float": float}.get(kind, str)
    converted = [convert(value) for value in values]
    return min(converted), max(converted)


def _profile_column(index: int, name: str, cells: list[tuple[int, str]]) -> tuple[dict, list[dict]]:
    """Return the profile and type-drift entries of one column.

    ``cells`` holds ``(line, value)`` for every data record.
    """
    present = [(line, value, _classify(value)) for line, value in cells if value != ""]
    values = [value for _, value, _ in present]
    kinds = [kind for _, _, kind in present]
    if {"int", "float"} <= set(kinds):
        kinds = ["float" if kind == "int" else kind for kind in kinds]

    # Counter keeps first-seen order, so max() resolves ties to the earliest type.
    counts = Counter(kinds)
    dominant = max(counts, key=counts.__getitem__) if counts else "string"
    column_type = dominant if len(counts) <= 1 else "string"

    drift = [
        {
            "line": line,
            "column_index": index,
            "column": name,
            "expected": dominant,
            "found": found,
            "value": value,
        }
        for (line, value, found), kind in zip(present, kinds)
        if kind != dominant
    ]
    null_count = len(cells) - len(present)
    low, high = _bounds(column_type, values)
    column = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_count / len(cells) if cells else 0.0,
        "distinct_count": len(set(values)),
        "min": low,
        "max": high,
    }
    return column, drift


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and report data-quality anomalies.

    Args:
        text: CSV document, header first.  Raises ``TypeError`` when it is not
            a ``str`` and ``ValueError`` when :mod:`csv` cannot parse it.
        delimiter: Field delimiter, or ``None`` to detect it.  Raises
            ``TypeError`` for a non-string and ``ValueError`` unless it is one
            character other than ``"``, carriage return or line feed.
        high_null_threshold: Null rate from ``0`` to ``1`` at which a column is
            reported.  Raises ``TypeError`` for a non-number (including
            ``bool``) and ``ValueError`` outside that range.

    Returns:
        A dict with ``dialect``, ``row_count`` (data records), ``column_count``,
        ``columns`` and ``anomalies`` as described in the module docstring.
        Input without any non-blank record has no columns and no anomalies.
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
        raise ValueError(f"high_null_threshold must be between 0 and 1, got {high_null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    header_line, header = records[0] if records else (1, [])
    rows = records[1:]
    width = len(header)

    ragged = [
        {"line": line, "expected": width, "found": len(fields)}
        for line, fields in rows
        if len(fields) != width
    ]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    duplicates = [
        {"line": header_line, "name": name, "column_indexes": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    columns = []
    drift = []
    high_null = []
    for offset, name in enumerate(header):
        cells = [(line, fields[offset] if offset < len(fields) else "") for line, fields in rows]
        column, column_drift = _profile_column(offset + 1, name, cells)
        columns.append(column)
        drift.extend(column_drift)
        if rows and column["null_rate"] >= high_null_threshold:
            high_null.append(
                {"column_index": offset + 1, "column": name, "null_rate": column["null_rate"]}
            )

    line_break = _LINE_BREAK.search(text)
    return {
        "dialect": {
            "delimiter": delimiter,
            "quotechar": '"',
            "line_terminator": line_break.group() if line_break else None,
        },
        "row_count": len(rows),
        "column_count": width,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
