"""Recommend SHA-256 unique indexes plus ``USING hash`` lookups for oversized text keys.

Pure standard library and purely static: nothing connects to a database.

PostgreSQL B-tree index entries are capped at roughly a third of a page
(2704 bytes on the default 8 kB page).  A plain ``UNIQUE`` constraint or
B-tree index on an unbounded ``text``/``bytea`` key -- or a ``varchar(n)``
whose worst-case UTF-8 size exceeds the cap -- fails at insert time once a
large value arrives.  :func:`advise_hash_indexes` recommends, for each such
key column:

- a unique **expression** index on the SHA-256 digest of the value, which
  enforces uniqueness with a fixed 32-byte entry
  (``sha256(convert_to(col, 'UTF8'))`` for character types,
  ``sha256(col)`` for ``bytea``; ``sha256`` is built in since PostgreSQL 11);
- a ``USING hash`` index on the column itself, which serves ``col = $1``
  lookups with a 4-byte hash code per entry, whatever the value size.

Columns whose size provably fits the cap (an explicit ``max_bytes`` or a
small enough ``varchar(n)``/``char(n)``) are reported as ``keep_btree`` with
no statements.  Non-unique columns only get the hash lookup index.

The output is deterministic: recommendations are sorted by schema, table and
column, index names are derived from those identifiers (truncated to 63 bytes
with a short SHA-256 suffix when needed) and nothing depends on input order,
the clock or the environment.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "BTREE_MAX_ENTRY_BYTES",
    "HASH_INDEX",
    "KEEP_BTREE",
    "HashIndexAdvice",
    "HashIndexRecommendation",
    "KeyColumn",
    "advise_hash_indexes",
    "quote_ident",
]

#: Largest B-tree entry PostgreSQL accepts on the default 8 kB page.
BTREE_MAX_ENTRY_BYTES = 2704

#: Action for a column that needs the SHA-256 unique / hash lookup pair.
HASH_INDEX = "hash_index"

#: Action for a column whose values fit a regular B-tree index.
KEEP_BTREE = "keep_btree"

#: Longest identifier PostgreSQL keeps (``NAMEDATALEN - 1``).
_MAX_IDENT_BYTES = 63

#: Worst-case bytes per character in UTF-8.
_UTF8_MAX_CHAR_BYTES = 4

_BARE_IDENT = re.compile(r"[a-z_][a-z0-9_$]*")

_CHAR_TYPE = re.compile(
    r"(?:text|varchar|character varying|char|character|bpchar)(?:\s*\(\s*(\d+)\s*\))?"
)

#: Reserved key words that must be quoted when used as identifiers.
_RESERVED = frozenset(
    {
        "all", "analyse", "analyze", "and", "any", "array", "as", "asc", "asymmetric",
        "both", "case", "cast", "check", "collate", "column", "constraint", "create",
        "current_catalog", "current_date", "current_role", "current_time",
        "current_timestamp", "current_user", "default", "deferrable", "desc", "distinct",
        "do", "else", "end", "except", "false", "fetch", "for", "foreign", "from", "grant",
        "group", "having", "in", "initially", "intersect", "into", "lateral", "leading",
        "limit", "localtime", "localtimestamp", "not", "null", "offset", "on", "only", "or",
        "order", "placing", "primary", "references", "returning", "select", "session_user",
        "some", "symmetric", "table", "then", "to", "trailing", "true", "union", "unique",
        "user", "using", "variadic", "when", "where", "window", "with",
    }
)

_COLUMN_FIELDS = frozenset({"schema", "table", "column", "data_type", "max_bytes", "unique"})


@dataclass(frozen=True)
class KeyColumn:
    """A text-like key column to advise on.

    ``data_type`` is a PostgreSQL type name: ``text``, ``varchar(n)`` /
    ``character varying(n)``, ``char(n)`` / ``character(n)``, ``bpchar`` or
    ``bytea``.  ``max_bytes`` is the largest value size in bytes, when known;
    it overrides the size implied by the declared type.  ``unique`` marks a
    key whose values must stay unique.  ``schema`` qualifies the table.
    """

    table: str
    column: str
    data_type: str = "text"
    max_bytes: int | None = None
    unique: bool = True
    schema: str = ""


@dataclass(frozen=True)
class HashIndexRecommendation:
    """Advice for one key column.

    ``action`` is :data:`HASH_INDEX` or :data:`KEEP_BTREE`.  ``size_bytes``
    is the worst-case value size used for the decision (``None`` when
    unbounded).  ``statements`` holds the ``CREATE INDEX`` DDL to apply, in
    order, and ``lookup_sql`` an equality query that the indexes serve.
    """

    schema: str
    table: str
    column: str
    data_type: str
    unique: bool
    size_bytes: int | None
    action: str
    reason: str
    statements: tuple[str, ...]
    lookup_sql: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "table": self.table,
            "column": self.column,
            "data_type": self.data_type,
            "unique": self.unique,
            "size_bytes": self.size_bytes,
            "action": self.action,
            "reason": self.reason,
            "statements": list(self.statements),
            "lookup_sql": self.lookup_sql,
        }


@dataclass(frozen=True)
class HashIndexAdvice:
    """Outcome of :func:`advise_hash_indexes`, sorted by schema, table and column."""

    recommendations: tuple[HashIndexRecommendation, ...]
    btree_limit_bytes: int

    @property
    def flagged(self) -> tuple[HashIndexRecommendation, ...]:
        """Recommendations whose action is :data:`HASH_INDEX`."""
        return tuple(item for item in self.recommendations if item.action == HASH_INDEX)

    @property
    def statements(self) -> tuple[str, ...]:
        """Every recommended DDL statement, in report order."""
        return tuple(statement for item in self.recommendations for statement in item.statements)

    def to_dict(self) -> dict[str, Any]:
        return {
            "btree_limit_bytes": self.btree_limit_bytes,
            "flagged_count": len(self.flagged),
            "recommendations": [item.to_dict() for item in self.recommendations],
        }

    def render_markdown(self) -> str:
        """Render the advice as a Markdown summary signed by the Ormas team."""
        lines = [
            "# Hash index advice",
            "",
            f"B-tree entry limit: {self.btree_limit_bytes} bytes. "
            f"Columns flagged: {len(self.flagged)} of {len(self.recommendations)}.",
            "",
        ]
        for item in self.recommendations:
            name = f"{item.schema}.{item.table}" if item.schema else item.table
            lines.append(f"## `{name}.{item.column}` ({item.data_type}): {item.action}")
            lines.append("")
            lines.append(item.reason)
            if item.statements:
                lines.extend(["", "```sql", *(f"{statement};" for statement in item.statements), "```"])
            lines.append("")
        lines.append("The Ormas team")
        return "\n".join(lines) + "\n"


def quote_ident(name: str) -> str:
    """Return ``name`` as a PostgreSQL identifier, double-quoting it only when needed."""
    if _BARE_IDENT.fullmatch(name) and name not in _RESERVED:
        return name
    return '"' + name.replace('"', '""') + '"'


def _index_name(table: str, column: str, suffix: str) -> str:
    """Derive a deterministic index name that fits PostgreSQL's 63-byte limit."""
    name = f"{table}_{column}_{suffix}"
    if len(name.encode("utf-8")) <= _MAX_IDENT_BYTES:
        return name
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    tail = f"_{digest}_{suffix}"
    budget = _MAX_IDENT_BYTES - len(tail)
    head = f"{table}_{column}".encode("utf-8")[:budget].decode("utf-8", errors="ignore")
    return head + tail


def _normalize_type(data_type: str) -> tuple[str, bool, int | None]:
    """Return ``(normalised_type, is_bytea, declared_max_bytes)`` for a key column type."""
    normalized = " ".join(data_type.lower().split())
    if normalized == "bytea":
        return normalized, True, None
    match = _CHAR_TYPE.fullmatch(normalized)
    if not match:
        raise ValueError(f"unsupported key column type {data_type!r}; expected text, varchar, char or bytea")
    if normalized.startswith("text") and match.group(1) is not None:
        raise ValueError(f"type 'text' takes no length modifier, got {data_type!r}")
    length = match.group(1)
    if length is None:
        # ``char``/``character`` without a modifier is ``char(1)``.
        if normalized in ("char", "character"):
            return normalized, False, _UTF8_MAX_CHAR_BYTES
        return normalized, False, None
    chars = int(length)
    if chars <= 0:
        raise ValueError(f"type length must be positive, got {data_type!r}")
    return normalized, False, chars * _UTF8_MAX_CHAR_BYTES


def _require_name(value: object, field: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string, got {type(value).__name__}")
    if not value.strip() and not (allow_empty and value == ""):
        raise ValueError(f"{field} must be a non-empty identifier")
    if "\x00" in value:
        raise ValueError(f"{field} must not contain NUL characters")
    return value


def _coerce_column(item: object) -> KeyColumn:
    if isinstance(item, KeyColumn):
        column = item
    elif isinstance(item, Mapping):
        unknown = sorted(str(key) for key in item if key not in _COLUMN_FIELDS)
        if unknown:
            raise ValueError(f"unknown key column fields: {', '.join(unknown)}")
        if "table" not in item or "column" not in item:
            raise ValueError("a key column needs 'table' and 'column'")
        column = KeyColumn(**item)
    else:
        raise TypeError(f"key columns must be KeyColumn or mapping, got {type(item).__name__}")
    _require_name(column.table, "table")
    _require_name(column.column, "column")
    _require_name(column.schema, "schema", allow_empty=True)
    if not isinstance(column.data_type, str):
        raise TypeError(f"data_type must be a string, got {type(column.data_type).__name__}")
    if column.max_bytes is not None:
        if isinstance(column.max_bytes, bool) or not isinstance(column.max_bytes, int):
            raise TypeError(f"max_bytes must be an int or None, got {type(column.max_bytes).__name__}")
        if column.max_bytes < 0:
            raise ValueError(f"max_bytes must be non-negative, got {column.max_bytes}")
    if not isinstance(column.unique, bool):
        raise TypeError(f"unique must be a bool, got {type(column.unique).__name__}")
    return column


def _recommend(column: KeyColumn, limit: int, concurrently: bool) -> HashIndexRecommendation:
    data_type, is_bytea, declared = _normalize_type(column.data_type)
    size = column.max_bytes if column.max_bytes is not None else declared
    table_sql = quote_ident(column.table)
    if column.schema:
        table_sql = f"{quote_ident(column.schema)}.{table_sql}"
    column_sql = quote_ident(column.column)
    digest_sql = f"sha256({column_sql})" if is_bytea else f"sha256(convert_to({column_sql}, 'UTF8'))"
    lookup_sql = f"SELECT * FROM {table_sql} WHERE {column_sql} = $1"

    if size is not None and size <= limit:
        return HashIndexRecommendation(
            schema=column.schema,
            table=column.table,
            column=column.column,
            data_type=data_type,
            unique=column.unique,
            size_bytes=size,
            action=KEEP_BTREE,
            reason=f"Values fit in {size} bytes, within the {limit}-byte B-tree entry limit; keep a B-tree index.",
            statements=(),
            lookup_sql=lookup_sql,
        )

    create = "CREATE INDEX CONCURRENTLY" if concurrently else "CREATE INDEX"
    create_unique = "CREATE UNIQUE INDEX CONCURRENTLY" if concurrently else "CREATE UNIQUE INDEX"
    statements: list[str] = []
    if column.unique:
        unique_name = quote_ident(_index_name(column.table, column.column, "sha256_key"))
        statements.append(f"{create_unique} {unique_name} ON {table_sql} (({digest_sql}))")
    hash_name = quote_ident(_index_name(column.table, column.column, "hash_idx"))
    statements.append(f"{create} {hash_name} ON {table_sql} USING hash ({column_sql})")

    size_text = "are unbounded" if size is None else f"can reach {size} bytes"
    if column.unique:
        detail = "enforce uniqueness on the SHA-256 digest and serve equality lookups with a hash index"
    else:
        detail = "serve equality lookups with a hash index"
    return HashIndexRecommendation(
        schema=column.schema,
        table=column.table,
        column=column.column,
        data_type=data_type,
        unique=column.unique,
        size_bytes=size,
        action=HASH_INDEX,
        reason=f"Values {size_text}, over the {limit}-byte B-tree entry limit; {detail}.",
        statements=tuple(statements),
        lookup_sql=lookup_sql,
    )


def advise_hash_indexes(
    columns: Iterable[KeyColumn | Mapping[str, Any]],
    *,
    btree_limit_bytes: int = BTREE_MAX_ENTRY_BYTES,
    concurrently: bool = False,
) -> HashIndexAdvice:
    """Advise SHA-256 unique and ``USING hash`` lookup indexes for oversized key columns.

    Args:
        columns: :class:`KeyColumn` instances or mappings with the same fields.
        btree_limit_bytes: Largest value size, in bytes, a B-tree entry may hold.
        concurrently: Emit ``CREATE [UNIQUE] INDEX CONCURRENTLY`` statements.

    Returns:
        A :class:`HashIndexAdvice` sorted by schema, table and column.

    Raises:
        TypeError: When an argument or column field has the wrong type.
        ValueError: On an empty or duplicate column, an unsupported data type,
            a negative ``max_bytes`` or a non-positive ``btree_limit_bytes``.
    """
    if isinstance(btree_limit_bytes, bool) or not isinstance(btree_limit_bytes, int):
        raise TypeError(f"btree_limit_bytes must be an int, got {type(btree_limit_bytes).__name__}")
    if btree_limit_bytes <= 0:
        raise ValueError(f"btree_limit_bytes must be positive, got {btree_limit_bytes}")
    if not isinstance(concurrently, bool):
        raise TypeError(f"concurrently must be a bool, got {type(concurrently).__name__}")
    if isinstance(columns, (str, bytes, bytearray, Mapping)) or not isinstance(columns, Iterable):
        raise TypeError(f"columns must be an iterable of key columns, got {type(columns).__name__}")

    seen: set[tuple[str, str, str]] = set()
    recommendations: list[HashIndexRecommendation] = []
    for item in columns:
        column = _coerce_column(item)
        key = (column.schema, column.table, column.column)
        if key in seen:
            raise ValueError(f"duplicate key column {'.'.join(part for part in key if part)}")
        seen.add(key)
        recommendations.append(_recommend(column, btree_limit_bytes, concurrently))

    recommendations.sort(key=lambda item: (item.schema, item.table, item.column))
    return HashIndexAdvice(recommendations=tuple(recommendations), btree_limit_bytes=btree_limit_bytes)
