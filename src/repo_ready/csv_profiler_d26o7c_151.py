"""Profile CSV text: dialect, column schema and data-quality anomalies.

Parsing uses the standard library :mod:`csv` module with ``"`` as the quote
character and strict quoting.  The first non-blank record is the header.

Dialect
-------
When no delimiter is given, each of ``,``, ``;``, tab and ``|`` is tried.  A
candidate qualifies when it parses the text and splits the header into at least
two fields.  The one with the most data rows matching the header width wins,
then the widest header, then the order listed above.  The fallback is ``,``.

Values and types
----------------
Only the empty string is null; values are never trimmed.  A non-null value is
``bool`` (``true``/``false``, any case), ``int`` (optionally signed ASCII
digits), ``float`` (decimal or exponent notation), ``iso_date`` (a valid
``YYYY-MM-DD`` date) or ``string``.  ``nan``, ``inf`` and numbers too large for
a finite float are strings.  A column has the single type shared by all its
non-null values; ``int`` mixed with ``float`` is ``float``; any other mix, or a
column with no values, is ``string``.

``distinct_count`` counts distinct non-null raw texts.  ``min`` and ``max`` are
numbers for numeric columns, booleans for ``bool`` columns, and strings
otherwise (compared by code point); both are ``None`` without values.

Rows
----
A row whose field count differs from the header is ragged.  It still counts
towards ``row_count``: missing cells are null and extra cells are ignored.  A
blank line is a ragged row with no fields, except in a one-column file, where
it is a null value.

Anomalies
---------
Each anomaly has ``kind``, ``line`` (1-based physical line on which the record
starts), ``column`` (1-based, ``None`` for whole-row anomalies), ``name`` and
``message``.

``ragged_row``
    Adds ``expected_fields`` and ``actual_fields``.
``duplicate_header``
    One per repeated header name (exact match); adds ``first_column``.
``high_null``
    The column's null rate is greater than ``null_threshold``.  ``line`` is
    the header line; ``null_lines`` lists the lines of the null rows.
``type_drift``
    A value unlike the column's dominant family (numeric, ``bool``,
    ``iso_date`` or ``string``; ties go to the family seen first).  Columns
    dominated by strings do not drift.  Adds ``expected_type``
    (``"numeric"``, ``"bool"`` or ``"iso_date"``) and ``actual_type``.

Anomalies are sorted by column (whole-row ones first), then line, then kind.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["CsvProfileError", "profile_csv"]

_CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
_QUOTECHAR = '"'
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class CsvProfileError(ValueError):
    """Raised when the text cannot be parsed as CSV."""


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every record from the header on."""
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=delimiter,
        quotechar=_QUOTECHAR,
        strict=True,
    )
    records: list[tuple[int, list[str]]] = []
    start = 1
    try:
        for fields in reader:
            if fields or records:
                records.append((start, fields))
            start = reader.line_num + 1
    except csv.Error as exc:
        raise CsvProfileError(f"malformed CSV at line {start}: {exc}") from exc
    return records


def _detect_delimiter(text: str) -> str:
    """Pick a delimiter as described in the module docstring."""
    best = ","
    best_score = (-1, -1)
    for candidate in _CANDIDATE_DELIMITERS:
        try:
            records = _read_records(text, candidate)
        except CsvProfileError:
            continue
        if not records or len(records[0][1]) < 2:
            continue
        width = len(records[0][1])
        score = (sum(len(fields) == width for _, fields in records[1:]), width)
        if score > best_score:
            best, best_score = candidate, score
    return best


def _classify(value: str) -> tuple[str, object]:
    """Return the type name and parsed form of a non-null value."""
    if value.lower() in ("true", "false"):
        return "bool", value.lower() == "true"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        if not _INT_RE.fullmatch(value):
            return "float", float(value)
        # Leading zeros are dropped so int() never hits its digit limit.
        magnitude = int(value.lstrip("+-").lstrip("0") or "0")
        return "int", -magnitude if value.startswith("-") else magnitude
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string", value
        return "iso_date", value
    return "string", value


def _family(kind: str) -> str:
    return "numeric" if kind in ("int", "float") else kind


def _anomaly(kind: str, line: int, column: int | None, name: str | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "name": name, "message": message}


def _profile_column(
    index: int,
    name: str,
    header_line: int,
    cells: list[tuple[int, str]],
    null_threshold: float,
) -> tuple[dict, list[dict]]:
    """Profile one column from its ``(line, raw value)`` cells."""
    null_lines = [line for line, value in cells if value == ""]
    typed = [(line, *_classify(value)) for line, value in cells if value != ""]
    kinds = {kind for _, kind, _ in typed}

    if len(kinds) == 1:
        column_type = next(iter(kinds))
    elif kinds == {"int", "float"}:
        column_type = "float"
    else:
        column_type = "string"

    if column_type == "string":
        values: list = [value for _, value in cells if value != ""]
    elif column_type == "float":
        values = [float(parsed) for _, _, parsed in typed]
    else:
        values = [parsed for _, _, parsed in typed]

    null_rate = len(null_lines) / len(cells) if cells else 0.0
    column = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": round(null_rate, 6),
        "distinct_count": len({value for _, value in cells if value != ""}),
        "min": min(values, default=None),
        "max": max(values, default=None),
    }

    anomalies: list[dict] = []
    if null_rate > null_threshold:
        message = f"{len(null_lines)} of {len(cells)} values are null"
        anomaly = _anomaly("high_null", header_line, index, name, message)
        anomaly["null_lines"] = null_lines
        anomalies.append(anomaly)

    # Insertion order makes max() resolve ties to the family seen first.
    counts: dict[str, int] = {}
    for _, kind, _ in typed:
        counts[_family(kind)] = counts.get(_family(kind), 0) + 1
    expected = max(counts, key=counts.__getitem__, default="string")
    if expected != "string":
        for line, kind, _ in typed:
            if _family(kind) != expected:
                message = f"expected {expected} value, got {kind}"
                anomaly = _anomaly("type_drift", line, index, name, message)
                anomaly["expected_type"] = expected
                anomaly["actual_type"] = kind
                anomalies.append(anomaly)

    return column, anomalies


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and report its schema and anomalies.

    Args:
        text: The CSV document.  Empty text (or only blank lines) yields a
            report with no columns, rows or anomalies.
        delimiter: One-character field delimiter, or ``None`` to detect it.
        null_threshold: A column is high-null when its null rate is greater
            than this number, from ``0`` to ``1``.

    Returns:
        A JSON-serializable dict with ``dialect`` (``delimiter`` and
        ``quotechar``), ``row_count`` (data rows), ``column_count``,
        ``columns`` (in header order, each with ``index``, ``name``, ``type``,
        ``null_count``, ``null_rate`` rounded to 6 places, ``distinct_count``,
        ``min`` and ``max``) and ``anomalies``.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: ``delimiter`` or ``null_threshold`` is out of range.
        CsvProfileError: ``text`` is not well-formed CSV.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be a str, got {type(delimiter).__name__}")
        if len(delimiter) != 1 or delimiter in (_QUOTECHAR, "\r", "\n"):
            raise ValueError(f"invalid delimiter: {delimiter!r}")
    if isinstance(null_threshold, bool) or not isinstance(null_threshold, (int, float)):
        raise TypeError(f"null_threshold must be a number, got {type(null_threshold).__name__}")
    if not 0 <= null_threshold <= 1:
        raise ValueError(f"null_threshold must be between 0 and 1, got {null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    header_line, header = records[0] if records else (1, [])
    width = len(header)

    anomalies: list[dict] = []
    first_seen: dict[str, int] = {}
    for index, name in enumerate(header, start=1):
        if name in first_seen:
            message = f"header {name!r} repeats column {first_seen[name]}"
            anomaly = _anomaly("duplicate_header", header_line, index, name, message)
            anomaly["first_column"] = first_seen[name]
            anomalies.append(anomaly)
        else:
            first_seen[name] = index

    rows: list[tuple[int, list[str]]] = []
    for line, fields in records[1:]:
        if not fields and width == 1:
            fields = [""]
        if len(fields) != width:
            message = f"expected {width} fields, got {len(fields)}"
            anomaly = _anomaly("ragged_row", line, None, None, message)
            anomaly["expected_fields"] = width
            anomaly["actual_fields"] = len(fields)
            anomalies.append(anomaly)
        rows.append((line, fields))

    columns: list[dict] = []
    for position, name in enumerate(header):
        cells = [
            (line, fields[position] if position < len(fields) else "") for line, fields in rows
        ]
        column, found = _profile_column(position + 1, name, header_line, cells, null_threshold)
        columns.append(column)
        anomalies.extend(found)

    anomalies.sort(key=lambda item: (item["column"] or 0, item["line"], item["kind"]))
    return {
        "dialect": {"delimiter": delimiter, "quotechar": _QUOTECHAR},
        "row_count": len(rows),
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }
