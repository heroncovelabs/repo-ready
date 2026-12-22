"""Plan idempotent PostgreSQL ``setval`` reseed statements from table metadata.

After rows are bulk-loaded with explicit key values (a restore, a copy from a
private repo fixture into a public repo database, a data migration), the
sequences behind integer primary keys lag behind the data and the next insert
fails with a duplicate key. :func:`plan_sequence_reseeds` takes the primary
key metadata of each table and emits one statement per sequence-backed key
column::

    SELECT setval(<sequence>, COALESCE(MAX("id"), 0) + 1, false) FROM "public"."orders";

The statement sets the sequence so that the next ``nextval`` returns
``MAX(id) + 1`` (or ``1`` on an empty table), so running it any number of times
leaves the same state: it is idempotent. The sequence is located as follows:

- a ``nextval('<name>'::regclass)`` column default names the sequence
  explicitly and that name is used as-is;
- ``serial``-family types and identity columns own their sequence, which is
  found at run time with ``pg_get_serial_sequence``.

Key columns that cannot be reseeded are reported as skipped with one reason:

- ``no_primary_key``: the table declares no primary key columns;
- ``non_integer``: the column type is not an integer type (``uuid``, ``text``);
- ``no_sequence``: an integer column with no sequence default or identity.

Malformed metadata (empty or over-long identifiers, duplicate tables or
columns, identity on a non-integer column, an unparseable ``nextval`` default)
raises :class:`ValueError`. Only the Python standard library is used and
results are sorted by schema, table and column, so plans are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

__all__ = [
    "SKIP_REASONS",
    "PrimaryKeyColumn",
    "ReseedPlan",
    "ReseedStatement",
    "SkippedColumn",
    "TableMetadata",
    "plan_sequence_reseeds",
    "quote_identifier",
    "quote_literal",
    "render_reseed_script",
]

SKIP_REASONS = ("no_primary_key", "non_integer", "no_sequence")

# PostgreSQL truncates identifiers longer than NAMEDATALEN - 1 bytes.
MAX_IDENTIFIER_BYTES = 63

_INTEGER_TYPES = frozenset({"smallint", "integer", "bigint", "int", "int2", "int4", "int8"})
_SERIAL_TYPES = frozenset({"smallserial", "serial", "bigserial", "serial2", "serial4", "serial8"})

_NEXTVAL = re.compile(r"nextval\(\s*'((?:[^']|'')+)'\s*(?:::\s*regclass)?\s*\)", re.IGNORECASE)


def _validate_identifier(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{what} must not be empty")
    if any(ord(char) < 32 for char in value):
        raise ValueError(f"{what} must not contain control characters: {value!r}")
    if len(value.encode("utf-8")) > MAX_IDENTIFIER_BYTES:
        raise ValueError(f"{what} exceeds {MAX_IDENTIFIER_BYTES} bytes: {value!r}")
    return value


def _normalize_type(data_type: str) -> str:
    return " ".join(data_type.lower().split())


@dataclass(frozen=True)
class PrimaryKeyColumn:
    """One primary key column: its name, SQL type, column default and identity flag."""

    name: str
    data_type: str
    default: str | None = None
    identity: bool = False

    def __post_init__(self) -> None:
        _validate_identifier(self.name, "column name")
        if not isinstance(self.data_type, str) or not self.data_type.strip():
            raise ValueError(f"column {self.name!r} must have a non-empty data type")
        if self.default is not None and not isinstance(self.default, str):
            raise TypeError(f"column {self.name!r} default must be a string or None")
        if not isinstance(self.identity, bool):
            raise TypeError(f"column {self.name!r} identity must be a bool")
        if self.identity and not self.is_integer:
            raise ValueError(f"identity column {self.name!r} must have an integer type")
        if self.identity and self.sequence_name is not None:
            raise ValueError(f"identity column {self.name!r} cannot also have a nextval default")

    @property
    def is_integer(self) -> bool:
        data_type = _normalize_type(self.data_type)
        return data_type in _INTEGER_TYPES or data_type in _SERIAL_TYPES

    @property
    def sequence_name(self) -> str | None:
        """The sequence literal named by a ``nextval`` default, or ``None``."""
        if self.default is None or "nextval" not in self.default.lower():
            return None
        match = _NEXTVAL.fullmatch(self.default.strip())
        if match is None:
            raise ValueError(f"column {self.name!r} has an unparseable nextval default: {self.default!r}")
        return match.group(1)

    @property
    def owns_sequence(self) -> bool:
        return self.identity or _normalize_type(self.data_type) in _SERIAL_TYPES


@dataclass(frozen=True)
class TableMetadata:
    """A table and its primary key columns; ``schema`` defaults to ``public``."""

    table: str
    primary_key: Sequence[PrimaryKeyColumn]
    schema: str = "public"

    def __post_init__(self) -> None:
        _validate_identifier(self.schema, "schema name")
        _validate_identifier(self.table, "table name")
        if isinstance(self.primary_key, (str, bytes)) or not isinstance(self.primary_key, Sequence):
            raise TypeError(f"primary_key of {self.qualified_name} must be a sequence of columns")
        seen: set[str] = set()
        for column in self.primary_key:
            if not isinstance(column, PrimaryKeyColumn):
                raise TypeError(f"primary_key of {self.qualified_name} must hold PrimaryKeyColumn values")
            if column.name in seen:
                raise ValueError(f"duplicate primary key column {column.name!r} in {self.qualified_name}")
            seen.add(column.name)

    @property
    def qualified_name(self) -> str:
        return f"{quote_identifier(self.schema)}.{quote_identifier(self.table)}"


@dataclass(frozen=True)
class ReseedStatement:
    """One ``setval`` statement; ``source`` is ``explicit`` or ``owned``."""

    schema: str
    table: str
    column: str
    source: str
    sql: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SkippedColumn:
    """A key column (``None`` for a table without a key) that cannot be reseeded."""

    schema: str
    table: str
    column: str | None
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ReseedPlan:
    statements: tuple[ReseedStatement, ...]
    skipped: tuple[SkippedColumn, ...]

    def to_dict(self) -> dict:
        return {
            "statements": [statement.to_dict() for statement in self.statements],
            "skipped": [skipped.to_dict() for skipped in self.skipped],
        }


def quote_identifier(name: str) -> str:
    """Quote ``name`` as a PostgreSQL identifier, doubling embedded quotes."""
    return '"' + name.replace('"', '""') + '"'


def quote_literal(text: str) -> str:
    """Quote ``text`` as a PostgreSQL string literal, doubling embedded quotes."""
    return "'" + text.replace("'", "''") + "'"


def _sequence_expression(table: TableMetadata, column: PrimaryKeyColumn) -> tuple[str, str] | None:
    sequence = column.sequence_name
    if sequence is not None:
        # The captured text is already a valid literal body, quotes doubled.
        return "explicit", f"'{sequence}'::regclass"
    if column.owns_sequence:
        lookup = f"pg_get_serial_sequence({quote_literal(table.qualified_name)}, {quote_literal(column.name)})"
        return "owned", lookup
    return None


def _build_statement(table: TableMetadata, column: PrimaryKeyColumn, sequence: str) -> str:
    return (
        f"SELECT setval({sequence}, COALESCE(MAX({quote_identifier(column.name)}), 0) + 1, false) "
        f"FROM {table.qualified_name};"
    )


def plan_sequence_reseeds(tables: Iterable[TableMetadata]) -> ReseedPlan:
    """Plan one idempotent ``setval`` statement per sequence-backed key column."""
    if isinstance(tables, (str, bytes)):
        raise TypeError("tables must be an iterable of TableMetadata")
    statements: list[ReseedStatement] = []
    skipped: list[SkippedColumn] = []
    seen: set[tuple[str, str]] = set()
    for table in tables:
        if not isinstance(table, TableMetadata):
            raise TypeError(f"expected TableMetadata, got {type(table).__name__}")
        key = (table.schema, table.table)
        if key in seen:
            raise ValueError(f"duplicate table {table.qualified_name}")
        seen.add(key)
        if not table.primary_key:
            skipped.append(SkippedColumn(table.schema, table.table, None, "no_primary_key"))
            continue
        for column in table.primary_key:
            if not column.is_integer:
                skipped.append(SkippedColumn(table.schema, table.table, column.name, "non_integer"))
                continue
            resolved = _sequence_expression(table, column)
            if resolved is None:
                skipped.append(SkippedColumn(table.schema, table.table, column.name, "no_sequence"))
                continue
            source, sequence = resolved
            sql = _build_statement(table, column, sequence)
            statements.append(ReseedStatement(table.schema, table.table, column.name, source, sql))
    statements.sort(key=lambda item: (item.schema, item.table, item.column))
    skipped.sort(key=lambda item: (item.schema, item.table, item.column or ""))
    return ReseedPlan(tuple(statements), tuple(skipped))


def render_reseed_script(plan: ReseedPlan) -> str:
    """Render ``plan`` as a SQL script; skipped columns are listed as comments."""
    lines = ["-- Idempotent sequence reseed plan generated by repo-ready.", "-- The Ormas team"]
    for skipped in plan.skipped:
        target = f"{quote_identifier(skipped.schema)}.{quote_identifier(skipped.table)}"
        if skipped.column is not None:
            target += f".{quote_identifier(skipped.column)}"
        lines.append(f"-- skipped {target}: {skipped.reason}")
    lines.extend(statement.sql for statement in plan.statements)
    return "\n".join(lines) + "\n"
