"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`re`).  Entry points:

- :func:`sniff_dialect` infers the delimiter, quote character and line
  terminator convention of CSV text.
- :func:`profile_csv` returns a :class:`CsvProfile` with, per column in header
  order, the inferred type (``int``, ``float``, ``bool``, ``iso_date`` or
  ``string``), null rate, distinct count and min/max bounds, plus anomalies:
  ragged rows, duplicate header names, high-null columns and type-drift rows.

Line numbers are 1-based physical line numbers of the source text, so a
record that spans several physical lines (quoted newlines) is reported at the
line on which it starts.  The header is line 1 (after skipping leading blank
lines still count toward line numbers: they are physical lines of the text).

Null cells are empty strings or whitespace-only strings.  A column's type is
the narrowest type that fits every non-null value, checked in the order
bool, int, float, iso_date, string.  ``bool`` accepts only the literal words
true/false (case-insensitive).  A column with no non-null values is ``string``.

Type drift: a row whose non-null value in a column does not fit the column's
inferred type is reported as a drift at that row's line.  Ragged rows are
rows whose field count differs from the header's field count (blank lines
are skipped and never counted as ragged).

:func:`profile_to_dict` returns a JSON-serialisable mapping with deterministic
key and list order.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from datetime import date

__all__ = [
    "COLUMN_TYPES",
    "ANOMALY_KINDS",
    "Anomaly",
    "ColumnProfile",
    "CsvDialect",
    "CsvProfile",
    "HIGH_NULL_THRESHOLD",
    "profile_csv",
    "profile_to_dict",
    "sniff_dialect",
]

#: Column types from most to least specific.
COLUMN_TYPES = ("bool", "int", "float", "iso_date", "string")

#: Anomaly kinds reported by :func:`profile_csv`.
ANOMALY_KINDS = ("ragged_row", "duplicate_header", "high_null", "type_drift")

#: A column whose null rate is strictly greater than this is ``high_null``.
HIGH_NULL_THRESHOLD = 0.5

#: A column takes the narrowest type fitting at least this share of its
#: non-null values; the remaining non-null values are reported as type drift.
DRIFT_THRESHOLD = 0.9

_CANDIDATE_DELIMITERS = ",;\t|"
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOL_WORDS = frozenset({"true", "false"})


@dataclass(frozen=True)
class CsvDialect:
    """Inferred CSV dialect: delimiter, quote character and line terminator."""

    delimiter: str
    quotechar: str
    lineterminator: str


@dataclass(frozen=True)
class Anomaly:
    """One data-quality finding with its 1-based source line number.

    ``column`` is the header name (or ``None`` for row-level findings);
    ``detail`` is a short human-readable explanation.
    """

    kind: str
    line: int
    column: str | None
    detail: str


@dataclass(frozen=True)
class ColumnProfile:
    """Profile of one column; min/max are ``None`` when the column has no values.

    ``min_value``/``max_value`` are strings holding the smallest/largest
    non-null value under the column's type ordering (numeric, boolean
    ``false < true``, or lexicographic for dates and strings).
    """

    name: str
    index: int
    type: str
    count: int
    null_count: int
    null_rate: float
    distinct_count: int
    min_value: str | None
    max_value: str | None


@dataclass(frozen=True)
class CsvProfile:
    """Full profile of a CSV document."""

    dialect: CsvDialect
    row_count: int
    columns: tuple[ColumnProfile, ...]
    anomalies: tuple[Anomaly, ...]


def _check_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if not text.strip():
        raise ValueError("CSV text is empty")
    return text


def sniff_dialect(text: str) -> CsvDialect:
    """Infer the dialect of ``text`` using :class:`csv.Sniffer` with a fallback.

    The delimiter is restricted to ``,;\\t|``.  When sniffing fails the comma
    dialect is used.  The line terminator is ``\\r\\n`` when the text contains
    that sequence, otherwise ``\\n``.  Raises :class:`ValueError` on empty text.
    """
    text = _check_text(text)
    terminator = "\r\n" if "\r\n" in text else "\n"
    sample = text[:4096]
    delimiter = ","
    quotechar = '"'
    try:
        sniffed = csv.Sniffer().sniff(sample, delimiters=_CANDIDATE_DELIMITERS)
        delimiter = sniffed.delimiter
        quotechar = sniffed.quotechar or '"'
    except csv.Error:
        # Sniffing is ambiguous for single-column or quote-free data; the
        # comma dialect is the documented fallback.
        pass
    return CsvDialect(delimiter=delimiter, quotechar=quotechar, lineterminator=terminator)


def _is_null(value: str) -> bool:
    return value.strip() == ""


def _fits(value: str, column_type: str) -> bool:
    """Return True when a non-null ``value`` is compatible with ``column_type``."""
    v = value.strip()
    if column_type == "bool":
        return v.lower() in _BOOL_WORDS
    if column_type == "int":
        return _is_int(v)
    if column_type == "float":
        return _is_float(v)
    if column_type == "iso_date":
        return _is_iso_date(v)
    return True


def _is_int(v: str) -> bool:
    body = v[1:] if v[:1] in "+-" else v
    return body.isdigit() and body.isascii()


def _is_float(v: str) -> bool:
    # Reject underscores and words such as inf/nan: only plain decimal numbers.
    if "_" in v or not re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", v):
        return False
    return True


def _is_iso_date(v: str) -> bool:
    if not _ISO_DATE_RE.match(v):
        return False
    try:
        date.fromisoformat(v)
    except ValueError:
        return False
    return True


def _sort_key(value: str, column_type: str) -> tuple:
    v = value.strip()
    if column_type == "int":
        return (int(v),)
    if column_type == "float":
        return (float(v),)
    if column_type == "bool":
        return (v.lower() == "true",)
    return (v,)


def _read_records(text: str, dialect: CsvDialect) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record of ``text``.

    ``start_line`` is the 1-based physical line on which the record starts.
    Blank lines are skipped.  Malformed CSV raises :class:`ValueError`.
    """
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect.delimiter,
        quotechar=dialect.quotechar,
    )
    records: list[tuple[int, list[str]]] = []
    try:
        previous = 0
        for fields in reader:
            start = previous + 1
            previous = reader.line_num
            if fields:
                records.append((start, fields))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV at line {reader.line_num + 1}: {exc}") from None
    return records


def _infer_column_type(values: list[str]) -> str:
    """Return the narrowest type fitting at least :data:`DRIFT_THRESHOLD` of ``values``.

    Values that do not fit that type are type drift.  With no non-null values
    the column is ``string``.
    """
    if not values:
        return "string"
    for column_type in COLUMN_TYPES[:-1]:
        fitting = sum(_fits(v, column_type) for v in values)
        if fitting / len(values) >= DRIFT_THRESHOLD:
            return column_type
    return "string"


def profile_csv(text: str) -> CsvProfile:
    """Profile CSV ``text`` and return a :class:`CsvProfile`.

    The first non-blank record is the header.  Raises :class:`TypeError` for
    non-string input, :class:`ValueError` for empty text, text without a
    header, or malformed CSV.  Missing cells of short (ragged) rows count as
    nulls; extra cells of long rows are ignored for statistics.
    """
    text = _check_text(text)
    dialect = sniff_dialect(text)
    records = _read_records(text, dialect)
    if not records:
        raise ValueError("CSV text has no header row")

    header_line, header = records[0]
    width = len(header)
    rows = records[1:]
    anomalies: list[Anomaly] = []

    seen: dict[str, int] = {}
    for name in header:
        seen[name] = seen.get(name, 0) + 1
    for name, occurrences in seen.items():
        if occurrences > 1:
            anomalies.append(
                Anomaly(
                    kind="duplicate_header",
                    line=header_line,
                    column=name,
                    detail=f"header name {name!r} appears {occurrences} times",
                )
            )

    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(
                Anomaly(
                    kind="ragged_row",
                    line=line,
                    column=None,
                    detail=f"expected {width} fields, got {len(fields)}",
                )
            )

    row_count = len(rows)
    columns: list[ColumnProfile] = []
    for index, name in enumerate(header):
        cells = [(line, fields[index] if index < len(fields) else "") for line, fields in rows]
        present = [(line, cell) for line, cell in cells if not _is_null(cell)]
        column_type = _infer_column_type([cell for _, cell in present])
        for line, cell in present:
            if column_type != "string" and not _fits(cell, column_type):
                anomalies.append(
                    Anomaly(
                        kind="type_drift",
                        line=line,
                        column=name,
                        detail=f"value {cell.strip()!r} does not fit type {column_type}",
                    )
                )
        values = [cell.strip() for _, cell in present]
        null_count = row_count - len(values)
        null_rate = null_count / row_count if row_count else 0.0
        if null_rate > HIGH_NULL_THRESHOLD:
            anomalies.append(
                Anomaly(
                    kind="high_null",
                    line=header_line,
                    column=name,
                    detail=f"null rate {null_rate:.4f} exceeds {HIGH_NULL_THRESHOLD}",
                )
            )
        # Bounds use only values that fit the column type; drifted values are
        # already reported as anomalies and may not be orderable as that type.
        fitting_values = [v for v in values if column_type == "string" or _fits(v, column_type)]
        if fitting_values:
            ordered = sorted(fitting_values, key=lambda v: _sort_key(v, column_type))
            min_value, max_value = ordered[0], ordered[-1]
        else:
            min_value = max_value = None
        columns.append(
            ColumnProfile(
                name=name,
                index=index,
                type=column_type,
                count=len(values),
                null_count=null_count,
                null_rate=round(null_rate, 6),
                distinct_count=len(set(values)),
                min_value=min_value,
                max_value=max_value,
            )
        )

    anomalies.sort(key=lambda a: (a.line, ANOMALY_KINDS.index(a.kind), a.column or ""))
    return CsvProfile(
        dialect=dialect,
        row_count=row_count,
        columns=tuple(columns),
        anomalies=tuple(anomalies),
    )


def profile_to_dict(profile: CsvProfile) -> dict:
    """Return a JSON-serialisable dict of ``profile`` in column and line order."""
    if not isinstance(profile, CsvProfile):
        raise TypeError(f"profile must be CsvProfile, got {type(profile).__name__}")
    return {
        "dialect": {
            "delimiter": profile.dialect.delimiter,
            "quotechar": profile.dialect.quotechar,
            "lineterminator": profile.dialect.lineterminator,
        },
        "row_count": profile.row_count,
        "columns": [
            {
                "name": c.name,
                "index": c.index,
                "type": c.type,
                "count": c.count,
                "null_count": c.null_count,
                "null_rate": c.null_rate,
                "distinct_count": c.distinct_count,
                "min": c.min_value,
                "max": c.max_value,
            }
            for c in profile.columns
        ],
        "anomalies": [
            {"kind": a.kind, "line": a.line, "column": a.column, "detail": a.detail}
            for a in profile.anomalies
        ],
    }
