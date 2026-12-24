"""Parse a small DDL subset into a normalized, validated schema model.

:func:`parse_ddl` reads a string of ``;``-separated statements and returns a
:class:`Schema`. Supported statements:

- ``CREATE TABLE name (...)`` with column definitions and the table
  constraints ``PRIMARY KEY (...)``, ``FOREIGN KEY (...) REFERENCES t (...)``
  and ``UNIQUE (...)``, each optionally prefixed by ``CONSTRAINT name``;
- inline column constraints ``NOT NULL``, ``PRIMARY KEY``, ``UNIQUE`` and
  ``REFERENCES t (c)``;
- ``CREATE [UNIQUE] INDEX name ON table (cols)``.

Identifiers are case-folded to lower case and quotes are removed. Type text
is whitespace-normalized (``decimal(10, 2)`` becomes ``DECIMAL(10,2)``).
``DEFAULT`` clauses are not modelled. Comments starting with ``--`` are ignored.
A ``UNIQUE`` constraint, inline or table-level, is modelled as a unique
:class:`Index` named ``<table>_<columns>_key``.

Invalid input fails closed with :class:`SchemaValidationError`, whose ``code``
is one of :data:`CODES`. :func:`build_schema` rejects duplicate tables,
columns and index names, primary keys or indexes naming unknown columns, and
foreign keys whose columns or referenced (table, columns) do not exist or do
not match the primary key or a unique index of the referenced table.

Only the Python standard library is used. Output ordering is deterministic:
tables and indexes are sorted by name, columns keep declaration order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

__all__ = [
    "CODES",
    "Column",
    "ForeignKey",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "build_schema",
    "parse_ddl",
]

CODES = (
    "parse_error",
    "duplicate_table",
    "duplicate_column",
    "duplicate_index",
    "invalid_primary_key",
    "invalid_index",
    "invalid_foreign_key",
)


class SchemaValidationError(ValueError):
    """Raised for malformed or inconsistent DDL. ``code`` is one of :data:`CODES`."""

    def __init__(self, code: str, message: str) -> None:
        if code not in CODES:
            raise ValueError(f"unknown validation code: {code!r}")
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    nullable: bool = True


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False


@dataclass(frozen=True)
class ForeignKey:
    columns: tuple[str, ...]
    ref_table: str
    ref_columns: tuple[str, ...]


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...] = ()
    foreign_keys: tuple[ForeignKey, ...] = ()
    indexes: tuple[Index, ...] = ()

    def column(self, name: str) -> Column | None:
        for column in self.columns:
            if column.name == name:
                return column
        return None


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()

    def table(self, name: str) -> Table | None:
        for table in self.tables:
            if table.name == name:
                return table
        return None


_IDENT_RE = re.compile(r"^[a-z_][a-z0-9_$]*$")
_TYPE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_ ]*(\(\s*\d+\s*(,\s*\d+\s*)?\))?$")
_CONSTRAINT_KEYWORD_RE = re.compile(
    r"\b(NOT|NULL|PRIMARY|DEFAULT|REFERENCES|UNIQUE|CHECK|CONSTRAINT)\b", re.IGNORECASE
)
_INLINE_REFERENCES_RE = re.compile(r"\bREFERENCES\s+(\S+?)\s*\(([^()]*)\)", re.IGNORECASE)
_CREATE_TABLE_RE = re.compile(
    r"^CREATE\s+TABLE\s+(\S+?)\s*\((.*)\)$", re.IGNORECASE | re.DOTALL
)
_CREATE_INDEX_RE = re.compile(
    r"^CREATE\s+(UNIQUE\s+)?INDEX\s+(\S+)\s+ON\s+(\S+?)\s*\((.*)\)$",
    re.IGNORECASE | re.DOTALL,
)
_CONSTRAINT_PREFIX_RE = re.compile(r"^CONSTRAINT\s+\S+\s+(.*)$", re.IGNORECASE | re.DOTALL)
_PRIMARY_KEY_RE = re.compile(r"^PRIMARY\s+KEY\s*\((.*)\)$", re.IGNORECASE | re.DOTALL)
_UNIQUE_RE = re.compile(r"^UNIQUE\s*\((.*)\)$", re.IGNORECASE | re.DOTALL)
_FOREIGN_KEY_RE = re.compile(
    r"^FOREIGN\s+KEY\s*\((.*?)\)\s*REFERENCES\s+(\S+?)\s*\((.*)\)$", re.IGNORECASE | re.DOTALL
)


def _fail(code: str, message: str) -> None:
    raise SchemaValidationError(code, message)


def _strip_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        position = line.find("--")
        lines.append(line if position < 0 else line[:position])
    return "\n".join(lines)


def _split_statements(sql: str) -> list[str]:
    statements = []
    for raw in _strip_comments(sql).split(";"):
        statement = " ".join(raw.split())
        if statement:
            statements.append(statement)
    return statements


def _split_top_level(text: str) -> list[str]:
    """Split on commas outside parentheses; fail on unbalanced parentheses."""
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for char in text:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                _fail("parse_error", f"unbalanced parentheses in {text!r}")
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if depth != 0:
        _fail("parse_error", f"unbalanced parentheses in {text!r}")
    parts.append("".join(current).strip())
    return parts


def _identifier(token: str) -> str:
    """Return the normalized identifier or fail with ``parse_error``."""
    cleaned = token.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in "\"`":
        cleaned = cleaned[1:-1]
    cleaned = cleaned.lower()
    if not _IDENT_RE.match(cleaned):
        _fail("parse_error", f"invalid identifier {token!r}")
    return cleaned


def _column_list(text: str) -> tuple[str, ...]:
    parts = _split_top_level(text)
    if not text.strip() or any(not part for part in parts):
        _fail("parse_error", f"empty column list {text!r}")
    names = tuple(_identifier(part) for part in parts)
    if len(set(names)) != len(names):
        _fail("parse_error", f"repeated column in list {text!r}")
    return names


def _normalize_type(text: str) -> str:
    collapsed = re.sub(r"\s*([(),])\s*", r"\1", text.strip())
    return collapsed.upper()


def _parse_column(definition: str) -> tuple[Column, bool, bool, ForeignKey | None]:
    """Parse one column definition.

    Returns ``(column, is_primary_key, is_unique, inline_foreign_key)``.
    """
    pieces = definition.split(None, 1)
    if not pieces:
        _fail("parse_error", "empty column definition")
    name = _identifier(pieces[0])
    rest = pieces[1] if len(pieces) > 1 else ""

    foreign_key = None
    match = _INLINE_REFERENCES_RE.search(rest)
    if match:
        ref_columns = _column_list(match.group(2))
        if len(ref_columns) != 1:
            _fail("parse_error", f"inline reference on {name!r} needs exactly one column")
        foreign_key = ForeignKey((name,), _identifier(match.group(1)), ref_columns)
        rest = rest[: match.start()] + " " + rest[match.end():]

    keyword = _CONSTRAINT_KEYWORD_RE.search(rest)
    type_text = (rest[: keyword.start()] if keyword else rest).strip()
    constraints = (rest[keyword.start():] if keyword else "").upper()
    if not type_text:
        _fail("parse_error", f"column {name!r} has no type")
    if not _TYPE_RE.match(type_text):
        _fail("parse_error", f"invalid type {type_text!r} for column {name!r}")

    nullable = not re.search(r"\bNOT\s+NULL\b", constraints)
    is_pk = bool(re.search(r"\bPRIMARY\s+KEY\b", constraints))
    is_unique = bool(re.search(r"\bUNIQUE\b", constraints))
    column = Column(name, _normalize_type(type_text), nullable)
    return column, is_pk, is_unique, foreign_key


def _parse_create_table(statement: str) -> Table:
    match = _CREATE_TABLE_RE.match(statement)
    if not match:
        _fail("parse_error", f"unsupported statement {statement!r}")
    name = _identifier(match.group(1))
    body = match.group(2)
    columns: list[Column] = []
    primary_key: tuple[str, ...] | None = None
    foreign_keys: list[ForeignKey] = []
    indexes: list[Index] = []
    seen_unique: set[tuple[str, ...]] = set()

    def add_unique(columns_: tuple[str, ...]) -> None:
        if columns_ in seen_unique:
            return
        seen_unique.add(columns_)
        indexes.append(Index(f"{name}_{'_'.join(columns_)}_key", name, columns_, True))

    for part in _split_top_level(body):
        if not part:
            _fail("parse_error", f"empty definition in table {name!r}")
        stripped = part
        prefix = _CONSTRAINT_PREFIX_RE.match(part)
        if prefix:
            stripped = prefix.group(1).strip()
        pk = _PRIMARY_KEY_RE.match(stripped)
        unique = _UNIQUE_RE.match(stripped)
        fk = _FOREIGN_KEY_RE.match(stripped)
        if pk:
            if primary_key is not None:
                _fail("parse_error", f"table {name!r} declares more than one primary key")
            primary_key = _column_list(pk.group(1))
        elif unique:
            add_unique(_column_list(unique.group(1)))
        elif fk:
            foreign_keys.append(
                ForeignKey(
                    _column_list(fk.group(1)),
                    _identifier(fk.group(2)),
                    _column_list(fk.group(3)),
                )
            )
        elif re.match(r"^(PRIMARY|UNIQUE|FOREIGN|CHECK)\b", stripped, re.IGNORECASE):
            _fail("parse_error", f"unsupported table constraint {part!r}")
        else:
            column, is_pk, is_unique, inline_fk = _parse_column(part)
            columns.append(column)
            if is_pk:
                if primary_key is not None:
                    _fail("parse_error", f"table {name!r} declares more than one primary key")
                primary_key = (column.name,)
            if is_unique:
                add_unique((column.name,))
            if inline_fk is not None:
                foreign_keys.append(inline_fk)

    if not columns:
        _fail("parse_error", f"table {name!r} has no columns")
    return Table(
        name=name,
        columns=tuple(columns),
        primary_key=primary_key or (),
        foreign_keys=tuple(foreign_keys),
        indexes=tuple(indexes),
    )


def _parse_create_index(statement: str) -> Index:
    match = _CREATE_INDEX_RE.match(statement)
    if not match:
        _fail("parse_error", f"unsupported statement {statement!r}")
    return Index(
        name=_identifier(match.group(2)),
        table=_identifier(match.group(3)),
        columns=_column_list(match.group(4)),
        unique=bool(match.group(1)),
    )


def _validate(tables: list[Table], indexes: list[Index]) -> None:
    table_names: set[str] = set()
    for table in tables:
        if table.name in table_names:
            _fail("duplicate_table", f"table {table.name!r} is defined more than once")
        table_names.add(table.name)

    by_name = {table.name: table for table in tables}
    for table in tables:
        column_names: set[str] = set()
        for column in table.columns:
            if column.name in column_names:
                _fail("duplicate_column", f"column {column.name!r} repeats in table {table.name!r}")
            column_names.add(column.name)
        for key_column in table.primary_key:
            if key_column not in column_names:
                _fail("invalid_primary_key", f"primary key of {table.name!r} names unknown column {key_column!r}")

    index_names: set[str] = set()
    all_indexes = list(indexes) + [index for table in tables for index in table.indexes]
    for index in all_indexes:
        if index.name in index_names:
            _fail("duplicate_index", f"index {index.name!r} is defined more than once")
        index_names.add(index.name)
        table = by_name.get(index.table)
        if table is None:
            _fail("invalid_index", f"index {index.name!r} targets unknown table {index.table!r}")
        for column in index.columns:
            if table.column(column) is None:
                _fail("invalid_index", f"index {index.name!r} names unknown column {column!r}")

    for table in tables:
        for foreign_key in table.foreign_keys:
            for column in foreign_key.columns:
                if table.column(column) is None:
                    _fail("invalid_foreign_key", f"foreign key of {table.name!r} names unknown column {column!r}")
            target = by_name.get(foreign_key.ref_table)
            if target is None:
                _fail("invalid_foreign_key", f"foreign key of {table.name!r} references unknown table {foreign_key.ref_table!r}")
            for column in foreign_key.ref_columns:
                if target.column(column) is None:
                    _fail("invalid_foreign_key", f"foreign key of {table.name!r} references unknown column {column!r} of {target.name!r}")
            if len(foreign_key.columns) != len(foreign_key.ref_columns):
                _fail("invalid_foreign_key", f"foreign key of {table.name!r} has mismatched column counts")
            referenced_keys = {target.primary_key} | {
                index.columns for index in all_indexes if index.table == target.name and index.unique
            }
            if foreign_key.ref_columns not in referenced_keys:
                _fail(
                    "invalid_foreign_key",
                    f"foreign key of {table.name!r} must reference a primary or unique key of {target.name!r}",
                )


def build_schema(tables: Iterable[Table], indexes: Iterable[Index] = ()) -> Schema:
    """Validate ``tables`` and ``indexes`` and return a normalized :class:`Schema`.

    Raises:
        SchemaValidationError: With a code from :data:`CODES` for any
            duplicate, unknown reference or invalid key.
    """
    table_list = list(tables)
    index_list = list(indexes)
    _validate(table_list, index_list)
    normalized = []
    for table in table_list:
        own = [index for index in index_list if index.table == table.name] + list(table.indexes)
        normalized.append(replace(table, indexes=tuple(sorted(own, key=lambda i: i.name))))
    normalized.sort(key=lambda table: table.name)
    return Schema(tuple(normalized))


def parse_ddl(sql: str) -> Schema:
    """Parse DDL text into a validated, normalized :class:`Schema`.

    Raises:
        SchemaValidationError: ``parse_error`` for unsupported or malformed
            statements, or a validation code from :func:`build_schema`.
        TypeError: When ``sql`` is not a string.
    """
    if not isinstance(sql, str):
        raise TypeError("sql must be a string")
    tables: list[Table] = []
    indexes: list[Index] = []
    for statement in _split_statements(sql):
        if re.match(r"^CREATE\s+(UNIQUE\s+)?INDEX\b", statement, re.IGNORECASE):
            indexes.append(_parse_create_index(statement))
        elif re.match(r"^CREATE\s+TABLE\b", statement, re.IGNORECASE):
            tables.append(_parse_create_table(statement))
        else:
            _fail("parse_error", f"unsupported statement {statement!r}")
    return build_schema(tables, indexes)
