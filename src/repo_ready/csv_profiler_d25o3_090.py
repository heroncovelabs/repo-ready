"""Profile CSV text: dialect, column schema and data-quality anomalies.

Parsing
-------
Text is parsed with :mod:`csv` using ``"`` as the quote character.  When no
delimiter is given it is chosen from ``,``, ``;``, tab and ``|``: the one that
splits the header into at least two fields and gives the largest share of
records with the header's width wins, then the wider header, then the order
listed.  If none splits the header, ``,`` is used.

The first non-blank record is the header.  Every later record is a data row,
including blank lines (which have zero fields).  Line numbers are 1-based
physical lines; a record spanning several lines is reported at its first line.
Rows whose width differs from the header are *ragged*; they are reported and
left out of the column statistics.

Types
-----
An empty field is null; nothing else is.  Non-null values are classified as
``int``, ``float`` (finite decimal or exponent notation), ``bool`` (``true`` or
``false`` in any case), ``iso_date`` (a real ``YYYY-MM-DD`` date) or ``string``.
A column takes the numeric, ``bool`` or ``iso_date`` type held by more than half
of its non-null values (numeric is ``float`` if any such value is a float, else
``int``); otherwise it is ``string``.  Values that do not fit a non-string
column type are *type drift* and are excluded from ``min``/``max``.

Only the Python standard library is used; results are fully deterministic.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["CsvProfileError", "profile_csv"]

_DELIMITERS = (",", ";", "\t", "|")
_QUOTECHAR = '"'
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_NEWLINE_RE = re.compile(r"\r\n|\r|\n")


class CsvProfileError(ValueError):
    """Raised when :mod:`csv` cannot parse the text."""


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(first_line, fields)`` for every record in ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=_QUOTECHAR)
    records = []
    line = 1
    try:
        for fields in reader:
            records.append((line, fields))
            line = reader.line_num + 1
    except csv.Error as exc:
        raise CsvProfileError(f"line {line}: {exc}") from exc
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter that splits ``text`` most consistently."""
    best = ","
    best_score = (0.0, 0)
    for delimiter in _DELIMITERS:
        try:
            rows = [fields for _, fields in _records(text, delimiter) if fields]
        except CsvProfileError:
            continue
        if not rows or len(rows[0]) < 2:
            continue
        width = len(rows[0])
        score = (sum(len(row) == width for row in rows) / len(rows), width)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _classify(value: str) -> tuple[str, object]:
    """Return the type of a non-null ``value`` and its parsed form."""
    if value.lower() in ("true", "false"):
        return "bool", value.lower() == "true"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        if not _INT_RE.fullmatch(value):
            return "float", float(value)
        try:
            return "int", int(value)
        except ValueError:  # exceeds the interpreter's integer digit limit
            return "string", value
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string", value
        return "iso_date", value
    return "string", value


def _column_type(kinds: list[str]) -> str:
    """Return the column type for the types of its non-null values."""
    half = len(kinds) / 2
    if kinds.count("int") + kinds.count("float") > half:
        return "float" if "float" in kinds else "int"
    for kind in ("bool", "iso_date"):
        if kinds.count(kind) > half:
            return kind
    return "string"


def _profile_column(
    position: int, name: str, rows: list[tuple[int, list[str]]]
) -> tuple[dict, list[dict]]:
    """Return the profile and type-drift entries of the column at ``position``."""
    values = [(line, fields[position - 1]) for line, fields in rows]
    present = [(line, raw, *_classify(raw)) for line, raw in values if raw != ""]
    column_type = _column_type([kind for _, _, kind, _ in present])

    conforming: list = []
    drift = []
    for line, raw, kind, parsed in present:
        if column_type == "string":
            conforming.append(raw)
        elif column_type == "float" and kind in ("int", "float"):
            conforming.append(float(parsed))
        elif kind == column_type:
            conforming.append(parsed)
        else:
            drift.append(
                {
                    "line": line,
                    "position": position,
                    "name": name,
                    "expected_type": column_type,
                    "actual_type": kind,
                    "value": raw,
                }
            )

    null_count = len(values) - len(present)
    profile = {
        "position": position,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_count / len(values) if values else 0.0,
        "distinct_count": len({raw for _, raw, _, _ in present}),
        "min": min(conforming, default=None),
        "max": max(conforming, default=None),
    }
    return profile, drift


def _duplicate_headers(header: list[str], line: int) -> list[dict]:
    """Return one entry per repeated header name, in first-seen order."""
    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    return [
        {"name": name, "line": line, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]


def profile_csv(
    text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and report data-quality anomalies.

    Args:
        text: The CSV document.  Empty or blank-only text yields an empty report.
        delimiter: A single character other than ``"``, CR or LF, or ``None``
            to detect it.
        high_null_threshold: A column is high-null when it has at least one
            profiled row and its null rate is at or above this value (0 to 1).

    Returns:
        A JSON-serializable dict with ``dialect`` (``delimiter``, ``quotechar``,
        ``line_terminator`` or ``None``), ``row_count`` (data rows),
        ``profiled_row_count`` (rows that are not ragged), ``columns`` (in
        header order; positions are 1-based) and ``anomalies`` with
        ``ragged_rows`` (by line), ``duplicate_headers`` and
        ``high_null_columns`` (by column) and ``type_drift`` (by column, then
        line).

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If ``delimiter`` or ``high_null_threshold`` is out of range.
        CsvProfileError: If :mod:`csv` cannot parse the text.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if delimiter is not None:
        if not isinstance(delimiter, str):
            raise TypeError(f"delimiter must be a str, got {type(delimiter).__name__}")
        if len(delimiter) != 1 or delimiter in (_QUOTECHAR, "\r", "\n"):
            raise ValueError(f"invalid delimiter: {delimiter!r}")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise TypeError(
            f"high_null_threshold must be a number, got {type(high_null_threshold).__name__}"
        )
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be between 0 and 1, got {high_null_threshold}")

    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _records(text, delimiter)
    start = next((index for index, (_, fields) in enumerate(records) if fields), len(records))
    header_line, header = records[start] if start < len(records) else (1, [])
    data = records[start + 1 :]

    rows = []
    ragged = []
    for line, fields in data:
        if len(fields) == len(header):
            rows.append((line, fields))
        else:
            ragged.append(
                {"line": line, "expected_fields": len(header), "actual_fields": len(fields)}
            )

    columns = []
    drift: list[dict] = []
    for position, name in enumerate(header, start=1):
        profile, column_drift = _profile_column(position, name, rows)
        columns.append(profile)
        drift.extend(column_drift)

    high_null = [
        {key: column[key] for key in ("position", "name", "null_rate")}
        for column in columns
        if rows and column["null_rate"] >= high_null_threshold
    ]
    newline = _NEWLINE_RE.search(text)
    return {
        "dialect": {
            "delimiter": delimiter,
            "quotechar": _QUOTECHAR,
            "line_terminator": newline.group() if newline else None,
        },
        "row_count": len(data),
        "profiled_row_count": len(rows),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": _duplicate_headers(header, header_line),
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
