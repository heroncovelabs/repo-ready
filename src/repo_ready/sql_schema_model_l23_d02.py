"""Structured DDL parser and normalized schema model.

``parse_schema`` reads a subset of SQL DDL (``CREATE TABLE`` statements) using
only the standard library and returns a :class:`SchemaModel` made of frozen
dataclasses:

- :class:`Column` (name, normalized type, nullability, default, primary key);
- :class:`Index` (name, table, columns, unique flag);
- :class:`ForeignKey` (columns, referenced table, referenced columns);
- :class:`Table` (name, columns, primary key, indexes, foreign keys).

Identifiers are lower-cased and unquoted; types are upper-cased with
whitespace collapsed.  Duplicate table or column names, malformed statements
and foreign keys pointing at unknown tables or columns raise
:class:`SchemaValidationError` (fail closed).  Output is sorted by name so the
same input always yields the same model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "Column",
    "ForeignKey",
    "Index",
    "SchemaModel",
    "SchemaValidationError",
    "Table",
    "parse_schema",
]


class SchemaValidationError(ValueError):
    """Raised for malformed DDL, duplicate names or invalid foreign keys."""


@dataclass(frozen=True)
class Column:
    """A normalized column definition."""

    name: str
    type: str
    nullable: bool = True
    default: str | None = None
    primary_key: bool = False


@dataclass(frozen=True)
class Index:
    """A normalized index on one table."""

    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False


@dataclass(frozen=True)
class ForeignKey:
    """A foreign-key constraint from ``table`` to ``ref_table``."""

    table: str
    columns: tuple[str, ...]
    ref_table: str
    ref_columns: tuple[str, ...]


@dataclass(frozen=True)
class Table:
    """A normalized table with its columns and constraints."""

    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...] = ()
    indexes: tuple[Index, ...] = ()
    foreign_keys: tuple[ForeignKey, ...] = ()

    def column(self, name: str) -> Column | None:
        """Return the column called ``name`` or ``None``."""
        return next((col for col in self.columns if col.name == name), None)


@dataclass(frozen=True)
class SchemaModel:
    """A normalized schema: tables sorted by name."""

    tables: tuple[Table, ...] = field(default_factory=tuple)

    def table(self, name: str) -> Table | None:
        """Return the table called ``name`` or ``None``."""
        return next((tbl for tbl in self.tables if tbl.name == name), None)


_CREATE_RE = re.compile(
    r"^\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(?P<name>\S+?)\s*\((?P<body>.*)\)\s*;?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_INDEX_RE = re.compile(
    r"^\s*CREATE\s+(?P<unique>UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?(?P<name>\S+)\s+"
    r"ON\s+(?P<table>\S+?)\s*\((?P<cols>[^)]*)\)\s*;?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_FK_RE = re.compile(
    r"^(?:CONSTRAINT\s+\S+\s+)?FOREIGN\s+KEY\s*\((?P<cols>[^)]*)\)\s*REFERENCES\s+"
    r"(?P<ref>\S+?)\s*\((?P<refcols>[^)]*)\)\s*$",
    re.IGNORECASE | re.DOTALL,
)
_PK_RE = re.compile(
    r"^(?:CONSTRAINT\s+\S+\s+)?PRIMARY\s+KEY\s*\((?P<cols>[^)]*)\)\s*$",
    re.IGNORECASE | re.DOTALL,
)
_COL_RE = re.compile(r"^(?P<name>\S+)\s+(?P<rest>.+)$", re.DOTALL)
_TYPE_RE = re.compile(
    r"^(?P<type>[A-Za-z_][A-Za-z0-9_]*(?:\s*\([^)]*\))?(?:\s+(?:UNSIGNED|PRECISION|VARYING))*)"
    r"(?P<tail>.*)$",
    re.IGNORECASE | re.DOTALL,
)
_DEFAULT_RE = re.compile(
    r"\bDEFAULT\s+(?P<value>'[^']*'|\"[^\"]*\"|\([^)]*\)|[^\s]+)", re.IGNORECASE
)
_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _ident(raw: str) -> str:
    """Return a lower-cased, unquoted identifier or raise on malformed input."""
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"`":
        text = text[1:-1]
    elif len(text) >= 2 and text[0] == "[" and text[-1] == "]":
        text = text[1:-1]
    text = text.lower()
    if not _SQL_IDENT_RE.match(text):
        raise SchemaValidationError(f"invalid identifier: {raw.strip()!r}")
    return text


def _ident_list(raw: str) -> tuple[str, ...]:
    parts = [part for part in raw.split(",")]
    if not raw.strip() or any(not part.strip() for part in parts):
        raise SchemaValidationError(f"empty column list: {raw.strip()!r}")
    return tuple(_ident(part) for part in parts)


def _split_top_level(body: str) -> list[str]:
    """Split ``body`` on commas that are not nested in parentheses or quotes."""
    items: list[str] = []
    depth = 0
    quote: str | None = None
    current: list[str] = []
    for ch in body:
        if quote:
            current.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise SchemaValidationError("unbalanced parentheses in table body")
        elif ch == "," and depth == 0:
            items.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    if depth != 0 or quote is not None:
        raise SchemaValidationError("unbalanced parentheses or quotes in table body")
    last = "".join(current).strip()
    items.append(last)
    return items


def _split_statements(ddl: str) -> list[str]:
    """Split DDL on top-level semicolons after stripping ``--`` line comments."""
    lines = []
    for line in ddl.splitlines():
        if "--" in line:
            line = line[: line.index("--")]
        lines.append(line)
    statements: list[str] = []
    current: list[str] = []
    quote: str | None = None
    for ch in "\n".join(lines):
        if quote:
            current.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
        if ch == ";" and quote is None:
            statements.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    if quote is not None:
        raise SchemaValidationError("unterminated quoted string in DDL")
    tail = "".join(current).strip()
    if tail:
        statements.append(tail)
    return [stmt for stmt in statements if stmt]


def _parse_column(item: str) -> tuple[Column, bool]:
    """Return ``(column, inline_primary_key)`` for one column definition."""
    match = _COL_RE.match(item.strip())
    if not match:
        raise SchemaValidationError(f"malformed column definition: {item.strip()!r}")
    name = _ident(match.group("name"))
    rest = match.group("rest").strip()
    type_match = _TYPE_RE.match(rest)
    if not type_match:
        raise SchemaValidationError(f"missing type for column {name!r}")
    col_type = " ".join(type_match.group("type").upper().split())
    col_type = re.sub(r"\s*\(\s*", "(", col_type)
    col_type = re.sub(r"\s*\)", ")", col_type)
    col_type = re.sub(r"\s*,\s*", ",", col_type)
    tail = type_match.group("tail")

    default: str | None = None
    default_match = _DEFAULT_RE.search(tail)
    if default_match:
        default = default_match.group("value")
        tail = tail[: default_match.start()] + " " + tail[default_match.end() :]

    words = tail.upper().split()
    nullable = True
    primary_key = False
    i = 0
    while i < len(words):
        word = words[i]
        if word == "NOT" and i + 1 < len(words) and words[i + 1] == "NULL":
            nullable = False
            i += 2
        elif word == "NULL":
            i += 1
        elif word == "PRIMARY" and i + 1 < len(words) and words[i + 1] == "KEY":
            primary_key = True
            nullable = False
            i += 2
        else:
            raise SchemaValidationError(f"unsupported column option for {name!r}: {word}")
    return Column(name, col_type, nullable, default, primary_key), primary_key


def _parse_table(name_raw: str, body: str) -> Table:
    name = _ident(name_raw)
    columns: list[Column] = []
    primary_key: tuple[str, ...] = ()
    foreign_keys: list[ForeignKey] = []
    seen_pk = False
    for item in _split_top_level(body):
        if not item:
            raise SchemaValidationError(f"empty definition in table {name!r}")
        pk_match = _PK_RE.match(item)
        fk_match = _FK_RE.match(item)
        if pk_match:
            if seen_pk:
                raise SchemaValidationError(f"multiple primary keys in table {name!r}")
            seen_pk = True
            primary_key = _ident_list(pk_match.group("cols"))
        elif fk_match:
            foreign_keys.append(
                ForeignKey(
                    name,
                    _ident_list(fk_match.group("cols")),
                    _ident(fk_match.group("ref")),
                    _ident_list(fk_match.group("refcols")),
                )
            )
        elif re.match(r"^(CONSTRAINT|UNIQUE|CHECK|INDEX|KEY)\b", item, re.IGNORECASE):
            raise SchemaValidationError(f"unsupported table constraint in {name!r}: {item!r}")
        else:
            column, inline_pk = _parse_column(item)
            if inline_pk:
                if seen_pk:
                    raise SchemaValidationError(f"multiple primary keys in table {name!r}")
                seen_pk = True
                primary_key = (column.name,)
            columns.append(column)

    if not columns:
        raise SchemaValidationError(f"table {name!r} has no columns")
    column_names = [col.name for col in columns]
    duplicates = sorted({c for c in column_names if column_names.count(c) > 1})
    if duplicates:
        raise SchemaValidationError(f"duplicate column names in {name!r}: {duplicates}")
    known = set(column_names)
    for col_name in primary_key:
        if col_name not in known:
            raise SchemaValidationError(f"primary key column {col_name!r} not in {name!r}")
    columns = [
        Column(c.name, c.type, c.nullable and c.name not in primary_key, c.default,
               c.primary_key or c.name in primary_key)
        for c in columns
    ]
    return Table(
        name=name,
        columns=tuple(sorted(columns, key=lambda c: c.name)),
        primary_key=primary_key,
        foreign_keys=tuple(foreign_keys),
    )


def _parse_index(match: re.Match[str]) -> Index:
    return Index(
        name=_ident(match.group("name")),
        table=_ident(match.group("table")),
        columns=_ident_list(match.group("cols")),
        unique=match.group("unique") is not None,
    )


def parse_schema(ddl: str) -> SchemaModel:
    """Parse ``CREATE TABLE`` and ``CREATE [UNIQUE] INDEX`` statements.

    Raises :class:`SchemaValidationError` for non-string input, unsupported or
    malformed statements, duplicate table, column or index names, indexes on
    unknown tables, and foreign keys whose target table or columns are unknown
    or whose column counts differ.
    """
    if not isinstance(ddl, str):
        raise SchemaValidationError("ddl must be a string")

    tables: dict[str, Table] = {}
    indexes: list[Index] = []
    for stmt in _split_statements(ddl):
        table_match = _CREATE_RE.match(stmt)
        index_match = _INDEX_RE.match(stmt)
        if table_match:
            table = _parse_table(table_match.group("name"), table_match.group("body"))
            if table.name in tables:
                raise SchemaValidationError(f"duplicate table name: {table.name!r}")
            tables[table.name] = table
        elif index_match:
            indexes.append(_parse_index(index_match))
        else:
            raise SchemaValidationError(f"unsupported statement: {stmt[:60]!r}")

    seen_index: set[str] = set()
    per_table: dict[str, list[Index]] = {name: [] for name in tables}
    for index in indexes:
        if index.name in seen_index:
            raise SchemaValidationError(f"duplicate index name: {index.name!r}")
        seen_index.add(index.name)
        if index.table not in tables:
            raise SchemaValidationError(f"index {index.name!r} on unknown table {index.table!r}")
        table = tables[index.table]
        for col in index.columns:
            if table.column(col) is None:
                raise SchemaValidationError(
                    f"index {index.name!r} references unknown column {col!r}"
                )
        per_table[index.table].append(index)

    for table in tables.values():
        for fk in table.foreign_keys:
            target = tables.get(fk.ref_table)
            if target is None:
                raise SchemaValidationError(
                    f"foreign key in {table.name!r} references unknown table {fk.ref_table!r}"
                )
            if len(fk.columns) != len(fk.ref_columns):
                raise SchemaValidationError(f"foreign key column count mismatch in {table.name!r}")
            for col in fk.columns:
                if table.column(col) is None:
                    raise SchemaValidationError(f"foreign key column {col!r} not in {table.name!r}")
            for col in fk.ref_columns:
                if target.column(col) is None:
                    raise SchemaValidationError(
                        f"foreign key in {table.name!r} references unknown column "
                        f"{fk.ref_table}.{col}"
                    )

    finished = []
    for name in sorted(tables):
        table = tables[name]
        finished.append(
            Table(
                name=table.name,
                columns=table.columns,
                primary_key=table.primary_key,
                indexes=tuple(sorted(per_table[name], key=lambda i: i.name)),
                foreign_keys=table.foreign_keys,
            )
        )
    return SchemaModel(tables=tuple(finished))
