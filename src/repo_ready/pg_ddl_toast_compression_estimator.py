"""Estimate PostgreSQL TOAST compression savings for large JSON and text columns.

The estimator reads DDL to find ``json``, ``jsonb``, ``text``, ``xml`` and
character columns with their ``STORAGE`` and ``COMPRESSION`` settings, then
measures caller-supplied sample payloads against size-only simulations of the
``pglz`` and ``lz4`` compressors. It never connects to a database, so it works
the same on a public repo and a private repo.

The figures are estimates, not measurements of a live server:

- the compressors are approximations and may differ from the server by some bytes;
- the TOAST threshold is applied to each value on its own, although the server
  applies it to the whole row;
- ``jsonb`` is approximated by the size of its compact JSON text, not by its
  binary layout;
- indexes, page fill and alignment padding are ignored;
- a ``MAIN`` value moves out of line only when it cannot fit on one page.

DDL support covers ``CREATE TABLE``, ``DROP TABLE`` and the ``ALTER TABLE``
actions that add, drop or retype a column or set its storage or compression.
Renames are not followed, and table names are matched exactly as written
(``public.docs`` and ``docs`` are different tables).
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

from repo_ready.sql_migration_auditor import (
    _IDENT,
    _IDENT_PART,
    _paren_body,
    _split_statements,
    _split_top_level,
)

__all__ = [
    "ColumnEstimate",
    "PayloadColumn",
    "ToastReport",
    "estimate_toast_savings",
    "lz4_compressed_size",
    "parse_payload_columns",
    "pglz_compressed_size",
    "render_markdown",
]

# Server constants for the default 8 kB page.
TOAST_THRESHOLD = 2032
MAX_CHUNK_SIZE = 1996
MAX_INLINE_SIZE = 8160
_VARLENA_HEADER = 4
_COMPRESSED_HEADER = 8
_TOAST_POINTER = 18
# Line pointer, tuple header, chunk_id, chunk_seq and chunk_data header.
_CHUNK_OVERHEAD = 40

MAX_SAMPLE_BYTES = 1024 * 1024

STORAGE_MODES = ("plain", "external", "extended", "main")
COMPRESSION_METHODS = ("pglz", "lz4")
_COMPRESSIBLE = ("extended", "main")
# lz4 is preferred unless pglz saves this much more of the uncompressed size.
_PGLZ_MARGIN = 0.05

_FLAGS = re.IGNORECASE | re.DOTALL
_TYPE = re.compile(
    r"(jsonb|json|text|xml|character\s+varying|varchar|character|char|bpchar)(?![\w$])"
    r"(?:\s*\(\s*\d+\s*\))?(\s*\[|\s+ARRAY\b)?",
    _FLAGS,
)
_TYPE_ALIASES = {"character varying": "varchar", "character": "char", "bpchar": "char"}
_STORAGE = re.compile(r"\bSTORAGE\s+(\w+)", _FLAGS)
_COMPRESSION = re.compile(r"\bCOMPRESSION\s+(\w+|''|\"\w+\")", _FLAGS)
_CREATE_TABLE = re.compile(
    rf"CREATE\s+(?:(?:GLOBAL|LOCAL)\s+)?(?:(?:TEMP|TEMPORARY|UNLOGGED)\s+)?TABLE\s+"
    rf"(IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s*(.*)",
    _FLAGS,
)
_DROP_TABLE = re.compile(rf"DROP\s+TABLE\s+(?:IF\s+EXISTS\s+)?({_IDENT}(?:\s*,\s*{_IDENT})*)", _FLAGS)
_ALTER_TABLE = re.compile(rf"ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?({_IDENT})\s+(.*)", _FLAGS)
_TABLE_ELEMENT = re.compile(r"(?:CONSTRAINT|PRIMARY|UNIQUE|FOREIGN|CHECK|EXCLUDE|LIKE)\b", _FLAGS)
_COLUMN = re.compile(rf"({_IDENT})\s+(.*)", _FLAGS)
_ADD_COLUMN = re.compile(
    rf"ADD\s+(?!(?:CONSTRAINT|PRIMARY|UNIQUE|FOREIGN|CHECK|EXCLUDE)\b)(?:COLUMN\s+)?"
    rf"(IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s+(.*)",
    _FLAGS,
)
_DROP_COLUMN = re.compile(rf"DROP\s+(?!CONSTRAINT\b)(?:COLUMN\s+)?(?:IF\s+EXISTS\s+)?({_IDENT})", _FLAGS)
_ALTER_COLUMN = re.compile(rf"ALTER\s+(?:COLUMN\s+)?({_IDENT})\s+(.*)", _FLAGS)
_SET_TYPE = re.compile(r"(?:SET\s+DATA\s+)?TYPE\s+(.*)", _FLAGS)
_SET_OPTION = re.compile(r"SET\s+(?:STORAGE|COMPRESSION)\b", _FLAGS)


@dataclass(frozen=True)
class PayloadColumn:
    """A JSON or text column; ``compression`` is ``None`` when the server default applies."""

    table: str
    column: str
    type: str
    storage: str = "extended"
    compression: str | None = None

    @property
    def key(self) -> str:
        return f"{self.table}.{self.column}"


@dataclass(frozen=True)
class ColumnEstimate:
    """Estimated on-disk bytes for one column's samples under each option.

    ``savings_ratio`` is the share of ``uncompressed_bytes`` saved by
    ``best_method``. ``projected_savings_bytes`` scales the difference between
    the current and recommended settings to the table's row count, and is
    ``None`` when no row count was given.
    """

    table: str
    column: str
    type: str
    storage: str
    compression: str
    sample_count: int
    null_count: int
    large_count: int
    raw_bytes: int
    uncompressed_bytes: int
    current_bytes: int
    pglz_bytes: int
    lz4_bytes: int
    best_method: str
    savings_ratio: float
    recommendation: str
    statements: tuple[str, ...]
    projected_savings_bytes: int | None


@dataclass(frozen=True)
class ToastReport:
    """Estimates sorted by table and column, plus payload columns that had no samples."""

    columns: tuple[ColumnEstimate, ...]
    unsampled: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "columns": [{**asdict(c), "statements": list(c.statements)} for c in self.columns],
            "unsampled": list(self.unsampled),
        }


def _length_bytes(value: int) -> int:
    """Return the extension bytes LZ4 needs for a length stored in a 4-bit field."""
    return 0 if value < 15 else 1 + (value - 15) // 255


def lz4_compressed_size(data: bytes) -> int:
    """Return the approximate LZ4 block size of ``data`` using greedy matching."""
    length = len(data)
    table: dict[bytes, int] = {}
    size = 0
    anchor = 0
    i = 0
    # Block format: the last match starts 12+ bytes and ends 5+ bytes before the end.
    while i <= length - 12:
        key = data[i : i + 4]
        previous = table.get(key)
        table[key] = i
        if previous is None or i - previous > 65535:
            i += 1
            continue
        match = 4
        limit = length - 5 - i
        while match < limit and data[previous + match] == data[i + match]:
            match += 1
        literals = i - anchor
        size += 1 + _length_bytes(literals) + literals + 2 + _length_bytes(match - 4)
        i += match
        anchor = i
    literals = length - anchor
    return size + 1 + _length_bytes(literals) + literals


def pglz_compressed_size(data: bytes) -> int | None:
    """Return the approximate pglz stream size, or ``None`` if pglz would give up.

    Follows the server's default strategy: inputs under 32 bytes are skipped, a
    match must appear within the first 1024 output bytes, and at least 25% of
    the input must be saved.
    """
    length = len(data)
    if length < 32:
        return None
    history: dict[bytes, deque[int]] = {}
    size = 0
    items = 0
    found = False
    i = 0
    while i < length:
        if not found and size >= 1024:
            return None
        best = 0
        limit = min(273, length - i)
        if limit >= 3:
            for previous in reversed(history.get(data[i : i + 3], ())):
                if i - previous >= 4095:
                    break
                match = 3
                while match < limit and data[previous + match] == data[i + match]:
                    match += 1
                if match > best:
                    best = match
                    if best >= min(128, limit):
                        break
        # One control byte precedes every group of eight items.
        size += items % 8 == 0
        items += 1
        step = best or 1
        size += 1 if not best else 2 if best < 18 else 3
        found = found or bool(best)
        for position in range(i, i + step):
            history.setdefault(data[position : position + 3], deque(maxlen=16)).append(position)
        i += step
    return size if size < length * 0.75 else None


def _name(raw: str) -> str:
    """Normalise an identifier to the form that would be written in SQL."""
    parts = []
    for quoted, bare in _IDENT_PART.findall(raw):
        part = quoted.replace('""', '"') if quoted else bare.lower()
        if not re.fullmatch(r"[a-z_][a-z0-9_$]*", part):
            part = '"' + part.replace('"', '""') + '"'
        parts.append(part)
    return ".".join(parts)


def _option(pattern: re.Pattern, text: str, allowed: tuple[str, ...], current: str | None,
            default: str | None) -> str | None:
    """Return the setting named in ``text``, or ``current`` when none is named."""
    match = pattern.search(text)
    if not match:
        return current
    value = match.group(1).strip('"').lower()
    if value == "default":
        return default
    if value not in allowed:
        raise ValueError(f"unsupported setting in DDL: {' '.join(match.group(0).split())}")
    return value


def _column(table: str, name: str, definition: str) -> PayloadColumn | None:
    match = _TYPE.match(definition)
    if not match or match.group(2):
        return None
    kind = " ".join(match.group(1).lower().split())
    return PayloadColumn(
        table,
        name,
        _TYPE_ALIASES.get(kind, kind),
        _option(_STORAGE, definition, STORAGE_MODES, "extended", "extended"),
        _option(_COMPRESSION, definition, COMPRESSION_METHODS, None, None),
    )


def _alter(columns: dict[tuple[str, str], PayloadColumn], table: str, action: str) -> None:
    if match := _ADD_COLUMN.fullmatch(action):
        name = _name(match.group(2))
        added = _column(table, name, match.group(3))
        if added and not (match.group(1) and (table, name) in columns):
            columns[table, name] = added
    elif match := _DROP_COLUMN.match(action):
        columns.pop((table, _name(match.group(1))), None)
    elif match := _ALTER_COLUMN.fullmatch(action):
        key = (table, _name(match.group(1)))
        change = match.group(2)
        old = columns.get(key)
        if retype := _SET_TYPE.match(change):
            new = _column(*key, retype.group(1))
            if new is None:
                columns.pop(key, None)
            else:
                # A type change keeps settings made earlier on the column.
                columns[key] = PayloadColumn(
                    *key,
                    new.type,
                    old.storage if old else new.storage,
                    old.compression if old else new.compression,
                )
        elif old and _SET_OPTION.match(change):
            columns[key] = PayloadColumn(
                *key,
                old.type,
                _option(_STORAGE, change, STORAGE_MODES, old.storage, "extended"),
                _option(_COMPRESSION, change, COMPRESSION_METHODS, old.compression, None),
            )


def parse_payload_columns(ddl: str) -> list[PayloadColumn]:
    """Return the JSON and text columns left after applying ``ddl``, sorted by name.

    Array columns are ignored. Raises ``TypeError`` for non-string input and
    ``ValueError`` for an unknown storage or compression setting.
    """
    if not isinstance(ddl, str):
        raise TypeError("ddl must be a string")
    columns: dict[tuple[str, str], PayloadColumn] = {}
    tables: set[str] = set()
    for _, statement in _split_statements(ddl):
        if match := _CREATE_TABLE.match(statement):
            table = _name(match.group(2))
            rest = match.group(3)
            if match.group(1) and table in tables:
                continue
            tables.add(table)
            if not rest.startswith("("):
                continue
            for element in _split_top_level(_paren_body(rest) or ""):
                if _TABLE_ELEMENT.match(element):
                    continue
                if definition := _COLUMN.match(element):
                    name = _name(definition.group(1))
                    if found := _column(table, name, definition.group(2)):
                        columns[table, name] = found
        elif match := _DROP_TABLE.match(statement):
            for raw in _split_top_level(match.group(1)):
                table = _name(raw)
                tables.discard(table)
                for key in [key for key in columns if key[0] == table]:
                    del columns[key]
        elif match := _ALTER_TABLE.match(statement):
            table = _name(match.group(1))
            for action in _split_top_level(match.group(2)):
                _alter(columns, table, action)
    return [columns[key] for key in sorted(columns)]


def _reject_constant(value: str) -> None:
    raise ValueError(f"{value} is not valid JSON")


def _encode(column: PayloadColumn, value: object) -> bytes:
    """Return the bytes stored for one non-null sample of ``column``."""
    if not isinstance(value, str):
        raise TypeError(f"{column.key}: samples must be strings or None")
    try:
        if column.type in ("json", "jsonb"):
            parsed = json.loads(value, parse_constant=_reject_constant)
            if column.type == "jsonb":
                value = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
        data = value.encode("utf-8")
    except (ValueError, RecursionError):
        # The sample itself is left out of the message: it may be sensitive.
        raise ValueError(f"{column.key}: sample is not a valid {column.type} value") from None
    if len(data) > MAX_SAMPLE_BYTES:
        raise ValueError(f"{column.key}: sample exceeds {MAX_SAMPLE_BYTES} bytes")
    return data


def _external_size(payload: int) -> int:
    chunks = -(-payload // MAX_CHUNK_SIZE)
    return _TOAST_POINTER + payload + chunks * _CHUNK_OVERHEAD


def _stored_size(raw: int, compressed: int | None, storage: str, threshold: int) -> int:
    """Return the bytes used by a value of ``raw`` bytes.

    ``compressed`` is the compressor's stream size, or ``None`` if it failed.
    """
    plain = raw + _VARLENA_HEADER
    if storage == "plain" or plain <= threshold:
        return plain
    if storage == "external":
        return _external_size(raw)
    inline, payload = plain, raw
    if compressed is not None and compressed + _COMPRESSED_HEADER < plain:
        inline = compressed + _COMPRESSED_HEADER
        payload = compressed + _VARLENA_HEADER
    limit = MAX_INLINE_SIZE if storage == "main" else threshold
    return inline if inline <= limit else _external_size(payload)


def _recommend(column: PayloadColumn, sizes: Mapping[str, int], current: str, large: int,
               min_savings: float) -> tuple[str, float, str, tuple[str, ...], str]:
    """Return ``(best_method, ratio, recommendation, statements, target_size_key)``."""
    uncompressed = sizes["uncompressed"]

    def ratio(method: str) -> float:
        return (uncompressed - sizes[method]) / uncompressed if uncompressed else 0.0

    best = "pglz" if ratio("pglz") - ratio("lz4") > _PGLZ_MARGIN else "lz4"
    saved = ratio(best)
    prefix = f"ALTER TABLE {column.table} ALTER COLUMN {column.column} SET"
    compressing = column.storage in _COMPRESSIBLE
    if not large:
        return best, saved, "keep: no sample exceeds the TOAST threshold", (), "current"
    if saved < min_savings:
        if compressing:
            text = "store uncompressed: compression saves too little to justify the CPU cost"
            return best, saved, text, (f"{prefix} STORAGE EXTERNAL;",), "uncompressed"
        return best, saved, "keep: compression would save too little", (), "current"
    statements = []
    if not compressing:
        statements.append(f"{prefix} STORAGE EXTENDED;")
    elif sizes[best] >= sizes["current"]:
        return best, saved, f"keep: {current} is already as small as the alternative", (), "current"
    if current != best:
        statements.append(f"{prefix} COMPRESSION {best};")
    return best, saved, f"compress with {best}", tuple(statements), best


def estimate_toast_savings(
    ddl: str,
    samples: Mapping[str, Sequence[str | None]],
    *,
    row_counts: Mapping[str, int] | None = None,
    default_compression: str = "pglz",
    threshold: int = TOAST_THRESHOLD,
    min_savings: float = 0.10,
) -> ToastReport:
    """Estimate compression savings for the payload columns declared in ``ddl``.

    ``samples`` maps ``"table.column"`` to representative values (``None`` for
    NULL) and ``row_counts`` maps table names to row totals. Both use lower-case
    names unless the identifier was quoted in the DDL.

    Raises ``ValueError`` or ``TypeError`` for unknown columns or tables, invalid
    samples (including oversized ``plain`` values) and out-of-range options.
    """
    if default_compression not in COMPRESSION_METHODS:
        raise ValueError("default_compression must be 'pglz' or 'lz4'")
    if type(threshold) is not int or not 128 <= threshold <= MAX_INLINE_SIZE:
        raise ValueError(f"threshold must be an integer from 128 to {MAX_INLINE_SIZE}")
    if not 0 <= min_savings <= 1:
        raise ValueError("min_savings must be between 0 and 1")

    columns = parse_payload_columns(ddl)
    by_key = {column.key: column for column in columns}
    unknown = sorted(set(samples) - set(by_key))
    if unknown:
        raise ValueError(f"samples given for unknown payload columns: {', '.join(unknown)}")
    row_counts = row_counts or {}
    unknown = sorted(set(row_counts) - {column.table for column in columns})
    if unknown:
        raise ValueError(f"row counts given for unknown tables: {', '.join(unknown)}")
    if any(type(count) is not int or count < 0 for count in row_counts.values()):
        raise ValueError("row counts must be non-negative integers")

    estimates = []
    unsampled = []
    for column in columns:
        values: Iterable[str | None] = samples.get(column.key, ())
        if isinstance(values, (str, bytes)):
            raise TypeError(f"{column.key}: samples must be a sequence of values, not one string")
        values = list(values)
        if not values:
            unsampled.append(column.key)
            continue
        current = column.compression or default_compression
        sizes = {"uncompressed": 0, "pglz": 0, "lz4": 0, "current": 0}
        raw_bytes = nulls = large = 0
        for value in values:
            if value is None:
                nulls += 1
                continue
            data = _encode(column, value)
            raw = len(data)
            raw_bytes += raw
            is_large = raw + _VARLENA_HEADER > threshold
            large += is_large
            if column.storage == "plain" and raw + _VARLENA_HEADER > MAX_INLINE_SIZE:
                raise ValueError(f"{column.key}: sample is too large for PLAIN storage")
            streams = {
                "pglz": pglz_compressed_size(data) if is_large else None,
                "lz4": lz4_compressed_size(data) if is_large else None,
            }
            # "uncompressed" is EXTERNAL storage; each method assumes EXTENDED or MAIN.
            sizes["uncompressed"] += _stored_size(raw, None, "external", threshold)
            mode = column.storage if column.storage == "main" else "extended"
            for method, stream in streams.items():
                sizes[method] += _stored_size(raw, stream, mode, threshold)
            sizes["current"] += _stored_size(raw, streams[current], column.storage, threshold)

        best, saved, recommendation, statements, target = _recommend(
            column, sizes, current, large, min_savings
        )
        projected = None
        if column.table in row_counts:
            projected = (sizes["current"] - sizes[target]) * row_counts[column.table] // len(values)
        estimates.append(
            ColumnEstimate(
                table=column.table,
                column=column.column,
                type=column.type,
                storage=column.storage,
                compression=current,
                sample_count=len(values),
                null_count=nulls,
                large_count=large,
                raw_bytes=raw_bytes,
                uncompressed_bytes=sizes["uncompressed"],
                current_bytes=sizes["current"],
                pglz_bytes=sizes["pglz"],
                lz4_bytes=sizes["lz4"],
                best_method=best,
                savings_ratio=round(saved, 4),
                recommendation=recommendation,
                statements=statements,
                projected_savings_bytes=projected,
            )
        )
    return ToastReport(tuple(estimates), tuple(unsampled))


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def render_markdown(report: ToastReport) -> str:
    """Render ``report`` as a deterministic Markdown document."""
    lines = ["# TOAST compression estimate", ""]
    if report.columns:
        lines += [
            "| Column | Type | Current | Uncompressed | pglz | lz4 | Recommendation |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        lines += [
            f"| {_cell(f'{c.table}.{c.column}')} | {c.type} | {c.current_bytes} | {c.uncompressed_bytes} "
            f"| {c.pglz_bytes} | {c.lz4_bytes} | {c.recommendation} |"
            for c in report.columns
        ]
    else:
        lines.append("No sampled payload columns.")
    statements = [statement for c in report.columns for statement in c.statements]
    if statements:
        lines += ["", "## Suggested statements", "", "```sql", *statements, "```", ""]
        lines.append("New settings apply to newly written values; existing rows are not recompressed.")
    if report.unsampled:
        lines += ["", "## Columns without samples", ""]
        lines += [f"- {key}" for key in report.unsampled]
    lines += ["", "Sizes are estimated bytes for the sampled values.", "", "Prepared by The Ormas team.", ""]
    return "\n".join(lines)
