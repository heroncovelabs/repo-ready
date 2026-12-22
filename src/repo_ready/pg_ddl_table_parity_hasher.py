"""Hash typed table rows bit-exactly to prove public repo / private repo parity.

A PostgreSQL ``CREATE TABLE`` statement fixes the column order, types and
nullability of a table. :func:`parse_create_table` turns that DDL into a
:class:`TableSchema`; :func:`hash_table` then streams typed rows through it and
returns a :class:`TableDigest` holding the row count and SHA-256 digests of the
schema and of the row content. :func:`compare_parity` reports whether a public
repo digest and a private repo digest describe the same table data, and
:func:`check_table_parity` does all three steps at once.

Supported column types (aliases in brackets) and the Python values they take:

- ``smallint`` [``int2``, ``smallserial``], ``integer`` [``int``, ``int4``,
  ``serial``], ``bigint`` [``int8``, ``bigserial``]: ``int`` within range;
- ``boolean`` [``bool``]: ``bool``;
- ``numeric`` [``decimal``]: ``int`` or :class:`decimal.Decimal`;
- ``real`` [``float4``], ``double precision`` [``float8``]: ``float`` or an
  ``int`` that converts to ``float`` exactly;
- ``text``, ``varchar`` [``character varying``], with an optional length
  limit: ``str`` without NUL characters;
- ``bytea``: ``bytes``, ``bytearray`` or ``memoryview``;
- ``date``: :class:`datetime.date` (not a ``datetime``);
- ``timestamp`` [``timestamp without time zone``]: naive
  :class:`datetime.datetime`;
- ``timestamptz`` [``timestamp with time zone``]: aware
  :class:`datetime.datetime`, compared as the same instant in UTC;
- ``uuid``: :class:`uuid.UUID` or a string PostgreSQL would accept.

Each value is encoded canonically, so values PostgreSQL treats as equal hash
equally: ``Decimal("1.10")`` and ``Decimal("1.1")`` match, as do two aware
timestamps for the same instant and every ``NaN``. ``None`` is SQL ``NULL`` and
is rejected for ``NOT NULL`` and primary key columns. Rows are sequences in
column order or mappings keyed by column name. Unless ``ordered=True``, row
digests are sorted before they are combined, so the content digest does not
depend on row order but still counts duplicate rows.

Only the Python standard library is used; any invalid DDL, row or value raises
:class:`ParityHashError` naming the offending row and column.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import re
import struct
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal

__all__ = [
    "MISMATCHES",
    "PG_TYPES",
    "Column",
    "ParityHashError",
    "ParityReport",
    "TableDigest",
    "TableSchema",
    "check_table_parity",
    "compare_parity",
    "hash_table",
    "parse_create_table",
]

# Canonical column types, in the order they are documented.
PG_TYPES = (
    "smallint",
    "integer",
    "bigint",
    "boolean",
    "numeric",
    "real",
    "double precision",
    "text",
    "varchar",
    "bytea",
    "date",
    "timestamp",
    "timestamptz",
    "uuid",
)

# Mismatch codes in the order :func:`compare_parity` reports them.
MISMATCHES = ("table", "ordering", "schema", "row_count", "content")

_TYPE_ALIASES = {
    "smallint": "smallint",
    "int2": "smallint",
    "smallserial": "smallint",
    "integer": "integer",
    "int": "integer",
    "int4": "integer",
    "serial": "integer",
    "bigint": "bigint",
    "int8": "bigint",
    "bigserial": "bigint",
    "boolean": "boolean",
    "bool": "boolean",
    "numeric": "numeric",
    "decimal": "numeric",
    "real": "real",
    "float4": "real",
    "double precision": "double precision",
    "float8": "double precision",
    "text": "text",
    "varchar": "varchar",
    "character varying": "varchar",
    "bytea": "bytea",
    "date": "date",
    "timestamp": "timestamp",
    "timestamptz": "timestamptz",
    "uuid": "uuid",
}

_SERIAL_TYPES = frozenset({"smallserial", "serial", "bigserial"})

_INT_BOUNDS = {
    "smallint": (-(2**15), 2**15 - 1),
    "integer": (-(2**31), 2**31 - 1),
    "bigint": (-(2**63), 2**63 - 1),
}

_TABLE_CONSTRAINT_KEYWORDS = ("constraint", "primary", "unique", "check", "foreign", "exclude", "like")

_CREATE_TABLE_RE = re.compile(
    r"\s*create\s+(?:(?:temp|temporary|unlogged)\s+)?table\s+(?:if\s+not\s+exists\s+)?"
    r"(?P<name>(?:\"(?:[^\"]|\"\")+\"|[a-z_][a-z0-9_$]*)"
    r"(?:\s*\.\s*(?:\"(?:[^\"]|\"\")+\"|[a-z_][a-z0-9_$]*))*)"
    r"\s*\((?P<body>.*)\)\s*;?\s*",
    re.IGNORECASE | re.DOTALL,
)
_IDENTIFIER_RE = re.compile(r"\"((?:[^\"]|\"\")+)\"|([a-z_][a-z0-9_$]*)", re.IGNORECASE)
_TYPE_RE = re.compile(
    r"(?P<base>double\s+precision|character\s+varying|[a-z_][a-z0-9_]*)"
    r"(?:\s*\((?P<mods>[^)]*)\))?"
    r"(?P<tz>\s+with(?:out)?\s+time\s+zone)?"
    r"(?P<array>\s*\[)?",
    re.IGNORECASE,
)
_PRIMARY_KEY_COLUMNS_RE = re.compile(r"primary\s+key\s*\((?P<columns>[^)]*)\)", re.IGNORECASE)
_STRING_LITERAL_RE = re.compile(r"'(?:[^']|'')*'")

_NULL_MARKER = b"\x00"
_VALUE_MARKER = b"\x01"
_CANONICAL_NAN = b"\x7f\xf8\x00\x00\x00\x00\x00\x00"
_CANONICAL_NAN32 = b"\x7f\xc0\x00\x00"
_CONTENT_DOMAIN = b"pg-ddl-table-parity/content/v1\n"


class ParityHashError(ValueError):
    """Raised for DDL, rows or values that cannot be hashed canonically."""


@dataclass(frozen=True)
class Column:
    """One table column: ``length`` is the ``varchar(n)`` limit, if any."""

    name: str
    pg_type: str
    nullable: bool = True
    length: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class TableSchema:
    """A table name and its columns in declaration order."""

    name: str
    columns: tuple[Column, ...]

    @property
    def digest(self) -> str:
        """SHA-256 hex digest of the column layout; the table name is excluded."""
        layout = [[c.name, c.pg_type, c.nullable, c.length] for c in self.columns]
        canonical = json.dumps(layout, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return {"name": self.name, "columns": [c.to_dict() for c in self.columns]}


@dataclass(frozen=True)
class TableDigest:
    """Row count and SHA-256 hex digests of one copy of a table."""

    table: str
    row_count: int
    schema_digest: str
    content_digest: str
    ordered: bool

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ParityReport:
    """Outcome of comparing the public repo and private repo copies of a table."""

    public_repo: TableDigest
    private_repo: TableDigest
    mismatches: tuple[str, ...]

    @property
    def match(self) -> bool:
        return not self.mismatches

    def to_dict(self) -> dict:
        return {
            "match": self.match,
            "mismatches": list(self.mismatches),
            "public_repo": self.public_repo.to_dict(),
            "private_repo": self.private_repo.to_dict(),
        }


def _split_top_level(body: str) -> list[str]:
    """Split a table body on commas outside parentheses, quotes and comments."""
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    quote: str | None = None
    index = 0
    while index < len(body):
        char = body[index]
        if quote is not None:
            current.append(char)
            if char == quote:
                quote = None
        elif char in "'\"":
            quote = char
            current.append(char)
        elif body.startswith("--", index):
            newline = body.find("\n", index)
            index = len(body) if newline == -1 else newline
            continue
        elif char == "(":
            depth += 1
            current.append(char)
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise ParityHashError("unbalanced parentheses in table body")
            current.append(char)
        elif char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        index += 1
    if quote is not None or depth != 0:
        raise ParityHashError("unterminated quote or parenthesis in table body")
    parts.append("".join(current).strip())
    return parts


def _read_identifier(text: str) -> tuple[str, str]:
    """Return the leading identifier (folded like PostgreSQL) and the rest of ``text``."""
    match = _IDENTIFIER_RE.match(text)
    if match is None:
        raise ParityHashError(f"expected a column name in {text!r}")
    quoted, bare = match.groups()
    name = quoted.replace('""', '"') if quoted is not None else bare.lower()
    return name, text[match.end() :]


def _parse_identifier_list(text: str) -> list[str]:
    names = []
    for part in text.split(","):
        name, rest = _read_identifier(part.strip())
        if rest.strip():
            raise ParityHashError(f"malformed column list {text!r}")
        names.append(name)
    return names


def _parse_column(definition: str) -> Column:
    name, rest = _read_identifier(definition)
    type_match = _TYPE_RE.match(rest.lstrip())
    if type_match is None:
        raise ParityHashError(f"column {name!r} has no type")
    base = " ".join(type_match["base"].lower().split())
    mods = type_match["mods"]
    if type_match["array"]:
        raise ParityHashError(f"column {name!r} has unsupported array type")
    if type_match["tz"]:
        if base != "timestamp":
            raise ParityHashError(f"column {name!r}: time zone clause is only valid for timestamp")
        base = "timestamptz" if "without" not in type_match["tz"].lower() else "timestamp"
    pg_type = _TYPE_ALIASES.get(base)
    if pg_type is None:
        raise ParityHashError(f"column {name!r} has unsupported type {base!r}")
    length = None
    if mods is not None:
        mods = mods.strip()
        if pg_type == "varchar":
            if not mods.isascii() or not mods.isdigit() or int(mods) == 0:
                raise ParityHashError(f"column {name!r} has invalid varchar length {mods!r}")
            length = int(mods)
        elif pg_type not in ("numeric", "timestamp", "timestamptz"):
            raise ParityHashError(f"column {name!r}: type {pg_type!r} takes no modifiers")
    constraints = _STRING_LITERAL_RE.sub("''", rest.lstrip()[type_match.end() :]).lower()
    not_null = (
        base in _SERIAL_TYPES
        or re.search(r"\bnot\s+null\b", constraints) is not None
        or re.search(r"\bprimary\s+key\b", constraints) is not None
    )
    return Column(name=name, pg_type=pg_type, nullable=not not_null, length=length)


def parse_create_table(ddl: str) -> TableSchema:
    """Parse one PostgreSQL ``CREATE TABLE`` statement into a :class:`TableSchema`.

    Bare identifiers are folded to lower case and quoted ones kept verbatim.
    Inline ``NOT NULL`` and ``PRIMARY KEY`` clauses, serial types and a
    table-level ``PRIMARY KEY (...)`` make columns non-nullable; other
    table-level constraints and column defaults do not affect hashing.
    """
    if not isinstance(ddl, str):
        raise ParityHashError(f"DDL must be a string, got {type(ddl).__name__}")
    match = _CREATE_TABLE_RE.fullmatch(ddl)
    if match is None:
        raise ParityHashError("DDL is not a single CREATE TABLE statement")
    table_parts = []
    remaining = match["name"]
    while remaining:
        part, remaining = _read_identifier(remaining.strip())
        table_parts.append(part)
        remaining = remaining.strip().removeprefix(".")
    table = ".".join(table_parts)

    columns: list[Column] = []
    primary_key: list[str] = []
    for element in _split_top_level(match["body"]):
        if not element:
            raise ParityHashError(f"table {table!r} has an empty column definition")
        first_word = element.split(None, 1)[0].lower()
        if first_word in _TABLE_CONSTRAINT_KEYWORDS:
            pk_match = _PRIMARY_KEY_COLUMNS_RE.search(_STRING_LITERAL_RE.sub("''", element))
            if pk_match is not None:
                primary_key.extend(_parse_identifier_list(pk_match["columns"]))
            continue
        columns.append(_parse_column(element))

    if not columns:
        raise ParityHashError(f"table {table!r} declares no columns")
    names = [column.name for column in columns]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ParityHashError(f"table {table!r} has duplicate columns {duplicates}")
    unknown = sorted(set(primary_key) - set(names))
    if unknown:
        raise ParityHashError(f"table {table!r} primary key names unknown columns {unknown}")
    columns = [
        Column(c.name, c.pg_type, nullable=False, length=c.length) if c.name in primary_key else c
        for c in columns
    ]
    return TableSchema(name=table, columns=tuple(columns))


def _encode_int(value: object, pg_type: str) -> bytes:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ParityHashError(f"expected {pg_type} int, got {type(value).__name__}")
    low, high = _INT_BOUNDS[pg_type]
    if not low <= value <= high:
        raise ParityHashError(f"{value} is out of {pg_type} range")
    return str(value).encode("ascii")


def _encode_numeric(value: object) -> bytes:
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise ParityHashError(f"expected numeric int or Decimal, got {type(value).__name__}")
    number = Decimal(value)
    if number.is_nan():
        return b"NaN"
    if number.is_infinite():
        return b"-Infinity" if number < 0 else b"Infinity"
    sign, digits, exponent = number.as_tuple()
    exponent = int(exponent)  # always an int for finite values
    digit_text = "".join(map(str, digits)).lstrip("0")
    if not digit_text:
        return b"0"
    stripped = digit_text.rstrip("0")
    exponent += len(digit_text) - len(stripped)
    return f"{'-' if sign else ''}{stripped}e{exponent}".encode("ascii")


def _encode_float(value: object, pg_type: str) -> bytes:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ParityHashError(f"expected {pg_type} float, got {type(value).__name__}")
    if isinstance(value, int):
        try:
            converted = float(value)
        except OverflowError:
            converted = math.inf
        if converted != value:
            raise ParityHashError(f"int {value} has no exact {pg_type} representation")
        value = converted
    if math.isnan(value):
        return _CANONICAL_NAN32 if pg_type == "real" else _CANONICAL_NAN
    if pg_type == "double precision":
        return struct.pack(">d", value)
    try:
        return struct.pack(">f", value)
    except OverflowError:
        raise ParityHashError(f"{value!r} is out of real range") from None


def _encode_text(value: object, column: Column) -> bytes:
    if not isinstance(value, str):
        raise ParityHashError(f"expected {column.pg_type} str, got {type(value).__name__}")
    if "\x00" in value:
        raise ParityHashError("text values cannot contain NUL characters")
    if column.length is not None and len(value) > column.length:
        raise ParityHashError(f"value of {len(value)} characters exceeds varchar({column.length})")
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError:
        raise ParityHashError("text value is not valid Unicode") from None


def _encode_timestamp(value: object, pg_type: str) -> bytes:
    if not isinstance(value, datetime.datetime):
        raise ParityHashError(f"expected {pg_type} datetime, got {type(value).__name__}")
    aware = value.utcoffset() is not None
    if pg_type == "timestamp":
        if aware:
            raise ParityHashError("timestamp values must be naive datetimes")
        return value.replace(fold=0).isoformat(timespec="microseconds").encode("ascii")
    if not aware:
        raise ParityHashError("timestamptz values must be timezone-aware datetimes")
    utc = value.astimezone(datetime.timezone.utc)
    return utc.isoformat(timespec="microseconds").encode("ascii")


def _encode_uuid(value: object) -> bytes:
    if isinstance(value, uuid.UUID):
        return value.bytes
    if isinstance(value, str):
        try:
            return uuid.UUID(value.strip()).bytes
        except ValueError:
            raise ParityHashError(f"{value!r} is not a valid uuid") from None
    raise ParityHashError(f"expected uuid UUID or str, got {type(value).__name__}")


def _encode_value(value: object, column: Column) -> bytes:
    pg_type = column.pg_type
    if pg_type in _INT_BOUNDS:
        return _encode_int(value, pg_type)
    if pg_type == "boolean":
        if not isinstance(value, bool):
            raise ParityHashError(f"expected boolean bool, got {type(value).__name__}")
        return b"t" if value else b"f"
    if pg_type == "numeric":
        return _encode_numeric(value)
    if pg_type in ("real", "double precision"):
        return _encode_float(value, pg_type)
    if pg_type in ("text", "varchar"):
        return _encode_text(value, column)
    if pg_type == "bytea":
        if not isinstance(value, (bytes, bytearray, memoryview)):
            raise ParityHashError(f"expected bytea bytes, got {type(value).__name__}")
        return bytes(value)
    if pg_type == "date":
        if isinstance(value, datetime.datetime) or not isinstance(value, datetime.date):
            raise ParityHashError(f"expected date, got {type(value).__name__}")
        return value.isoformat().encode("ascii")
    if pg_type in ("timestamp", "timestamptz"):
        return _encode_timestamp(value, pg_type)
    return _encode_uuid(value)


def _row_values(row: object, schema: TableSchema) -> Sequence[object]:
    if isinstance(row, Mapping):
        names = [column.name for column in schema.columns]
        missing = [name for name in names if name not in row]
        extra = sorted(str(key) for key in row if key not in names)
        if missing or extra:
            raise ParityHashError(f"row keys do not match columns (missing {missing}, unexpected {extra})")
        return [row[name] for name in names]
    if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, Sequence):
        raise ParityHashError(f"row must be a sequence or mapping, got {type(row).__name__}")
    if len(row) != len(schema.columns):
        raise ParityHashError(f"row has {len(row)} values, expected {len(schema.columns)}")
    return row


def _row_digest(row: object, schema: TableSchema, row_index: int) -> bytes:
    try:
        values = _row_values(row, schema)
    except ParityHashError as error:
        raise ParityHashError(f"row {row_index}: {error}") from None
    hasher = hashlib.sha256()
    for column, value in zip(schema.columns, values):
        if value is None:
            if not column.nullable:
                raise ParityHashError(f"row {row_index}, column {column.name!r}: NULL in NOT NULL column")
            hasher.update(_NULL_MARKER)
            continue
        try:
            payload = _encode_value(value, column)
        except ParityHashError as error:
            raise ParityHashError(f"row {row_index}, column {column.name!r}: {error}") from None
        hasher.update(_VALUE_MARKER + struct.pack(">Q", len(payload)) + payload)
    return hasher.digest()


def hash_table(schema: TableSchema | str, rows: Iterable[object], *, ordered: bool = False) -> TableDigest:
    """Stream ``rows`` once and return their row count and canonical digests.

    ``schema`` is a :class:`TableSchema` or ``CREATE TABLE`` DDL. With
    ``ordered=True`` the content digest also depends on row order.
    """
    if isinstance(schema, str):
        schema = parse_create_table(schema)
    if not isinstance(schema, TableSchema):
        raise ParityHashError(f"schema must be a TableSchema or DDL string, got {type(schema).__name__}")
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Iterable):
        raise ParityHashError(f"rows must be an iterable of rows, got {type(rows).__name__}")
    row_digests = [_row_digest(row, schema, index) for index, row in enumerate(rows)]
    if not ordered:
        row_digests.sort()
    hasher = hashlib.sha256(_CONTENT_DOMAIN + (b"ordered\n" if ordered else b"unordered\n"))
    for digest in row_digests:
        hasher.update(digest)
    return TableDigest(
        table=schema.name,
        row_count=len(row_digests),
        schema_digest=schema.digest,
        content_digest=hasher.hexdigest(),
        ordered=ordered,
    )


def compare_parity(public_repo: TableDigest, private_repo: TableDigest) -> ParityReport:
    """Compare the public repo and private repo digests of a table.

    Content is only compared when both digests were taken with the same
    ``ordered`` setting; otherwise ``ordering`` is reported instead.
    """
    for label, digest in (("public repo", public_repo), ("private repo", private_repo)):
        if not isinstance(digest, TableDigest):
            raise ParityHashError(f"{label} digest must be a TableDigest, got {type(digest).__name__}")
    mismatches = []
    if public_repo.table != private_repo.table:
        mismatches.append("table")
    if public_repo.ordered != private_repo.ordered:
        mismatches.append("ordering")
    if public_repo.schema_digest != private_repo.schema_digest:
        mismatches.append("schema")
    if public_repo.row_count != private_repo.row_count:
        mismatches.append("row_count")
    if public_repo.ordered == private_repo.ordered and public_repo.content_digest != private_repo.content_digest:
        mismatches.append("content")
    return ParityReport(public_repo=public_repo, private_repo=private_repo, mismatches=tuple(mismatches))


def check_table_parity(
    ddl: str | TableSchema,
    public_repo_rows: Iterable[object],
    private_repo_rows: Iterable[object],
    *,
    ordered: bool = False,
) -> ParityReport:
    """Hash both row streams against one schema and compare the results."""
    schema = parse_create_table(ddl) if isinstance(ddl, str) else ddl
    return compare_parity(
        hash_table(schema, public_repo_rows, ordered=ordered),
        hash_table(schema, private_repo_rows, ordered=ordered),
    )
