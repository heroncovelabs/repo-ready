"""Parse PostgreSQL-flavoured DDL into a normalized, validated schema model.

:func:`parse_schema` accepts SQL text containing ``CREATE TABLE`` and
``CREATE [UNIQUE] INDEX`` statements and returns a :class:`Schema`.

Normalization rules:

- ``--`` line comments and ``/* ... */`` block comments are removed;
- identifiers are unquoted (double quotes removed) and lower-cased; they must
  match ``[a-z_][a-z0-9_$]*`` otherwise :class:`SchemaParseError` is raised;
- column types are whitespace-collapsed and lower-cased;
- inline ``UNIQUE`` and table-level ``UNIQUE (...)`` become named unique
  indexes called ``<table>_<columns joined by _>_key``.

Validation (fail closed, all raising :class:`SchemaError` subclasses):

- :class:`DuplicateNameError` for a table name, column name or index name that
  is defined twice;
- :class:`InvalidForeignKeyError` when a foreign key references an unknown
  table or column, or when its column count differs from the referenced count;
- :class:`SchemaParseError` for any other malformed or unsupported statement,
  unknown column in a key or index, or more than one primary key per table.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "Column",
    "DuplicateNameError",
    "ForeignKey",
    "Index",
    "InvalidForeignKeyError",
    "Schema",
    "SchemaError",
    "SchemaParseError",
    "Table",
    "parse_schema",
]


class SchemaError(ValueError):
    """Base class for every schema parse or validation error."""


class SchemaParseError(SchemaError):
    """Raised for malformed or unsupported DDL."""


class DuplicateNameError(SchemaError):
    """Raised when a table, column or index name is defined more than once."""


class InvalidForeignKeyError(SchemaError):
    """Raised when a foreign key targets an unknown table or column."""


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class ForeignKey:
    columns: tuple[str, ...]
    ref_table: str
    ref_columns: tuple[str, ...]


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...] = ()
    foreign_keys: tuple[ForeignKey, ...] = ()

    def column(self, name: str) -> Column | None:
        """Return the column called ``name`` or ``None``."""
        for col in self.columns:
            if col.name == name:
                return col
        return None


@dataclass(frozen=True)
class Schema:
    """A schema: ``tables`` maps table name to :class:`Table`, ``indexes`` maps index name to :class:`Index`."""

    tables: dict
    indexes: dict


_IDENT_RE = re.compile(r"^[a-z_][a-z0-9_$]*$")
_COMMENT_LINE = re.compile(r"--[^\n]*")
_COMMENT_BLOCK = re.compile(r"/\*.*?\*/", re.S)
_CREATE_TABLE = re.compile(
    r"^CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(\S+?)\s*\((.*)\)\s*$", re.I | re.S
)
_CREATE_INDEX = re.compile(
    r"^CREATE\s+(UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?(\S+)\s+ON\s+(\S+?)\s*\(([^()]*)\)\s*$",
    re.I | re.S,
)
_TABLE_CONSTRAINT = re.compile(
    r"^(?:CONSTRAINT\s+\S+\s+)?(PRIMARY\s+KEY|FOREIGN\s+KEY|UNIQUE)\b\s*(.*)$", re.I | re.S
)
_COLUMN_START = re.compile(r'^("[^"]+"|[A-Za-z_][\w$]*)\s+(.*)$', re.S)
_KEYWORD = re.compile(
    r"\b(NOT\s+NULL|NULL|DEFAULT|PRIMARY\s+KEY|REFERENCES|UNIQUE|CHECK|CONSTRAINT)\b", re.I
)
_DEFAULT = re.compile(
    r"\bDEFAULT\s+(.+?)(?=\s+(?:NOT\s+NULL|NULL|PRIMARY\s+KEY|REFERENCES|UNIQUE|CHECK|CONSTRAINT)\b|$)",
    re.I | re.S,
)
_INLINE_REF = re.compile(r"\bREFERENCES\s+(\S+?)\s*\(([^()]*)\)", re.I)
_REF_CLAUSE = re.compile(r"^\((.*?)\)\s*REFERENCES\s+(\S+?)\s*\(([^()]*)\)\s*$", re.I | re.S)


def _strip_comments(sql: str) -> str:
    sql = _COMMENT_BLOCK.sub(" ", sql)
    return _COMMENT_LINE.sub(" ", sql)


def _split_statements(sql: str) -> list[str]:
    """Split on top-level semicolons, ignoring quoted text."""
    parts: list[str] = []
    buf: list[str] = []
    quote = ""
    for ch in sql:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
            buf.append(ch)
        elif ch == ";":
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _split_top_level(text: str) -> list[str]:
    """Split a comma-separated list on commas outside parentheses and quotes."""
    items: list[str] = []
    buf: list[str] = []
    depth = 0
    quote = ""
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch in "'\"":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise SchemaParseError(f"unbalanced parenthesis in: {text!r}")
        elif ch == "," and depth == 0:
            items.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    if depth != 0 or quote:
        raise SchemaParseError(f"unbalanced parenthesis or quote in: {text!r}")
    last = "".join(buf).strip()
    items.append(last)
    return items


def _ident(raw: str) -> str:
    """Normalize one identifier; raise :class:`SchemaParseError` when invalid."""
    name = raw.strip()
    if len(name) >= 2 and name[0] == '"' and name[-1] == '"':
        name = name[1:-1]
    name = name.lower()
    if not _IDENT_RE.match(name):
        raise SchemaParseError(f"invalid identifier {raw.strip()!r}")
    return name


def _ident_list(raw: str) -> tuple[str, ...]:
    """Parse ``(a, b)`` or ``a, b`` into normalized identifiers."""
    text = raw.strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    parts = [p for p in _split_top_level(text)]
    if not text.strip() or any(not p for p in parts):
        raise SchemaParseError(f"empty identifier list: {raw!r}")
    return tuple(_ident(p) for p in parts)


def _parse_column(item: str) -> tuple[Column, bool, ForeignKey | None, bool]:
    """Return (column, is_primary_key, inline_foreign_key, is_unique)."""
    m = _COLUMN_START.match(item)
    if not m:
        raise SchemaParseError(f"malformed column definition: {item!r}")
    name = _ident(m.group(1))
    rest = m.group(2).strip()
    km = _KEYWORD.search(rest)
    col_type = (rest[: km.start()] if km else rest).strip()
    col_type = " ".join(col_type.split()).lower()
    if not col_type:
        raise SchemaParseError(f"column {name!r} has no type")
    if not re.match(r"^[a-z_][a-z0-9_ ,()]*$", col_type):
        raise SchemaParseError(f"unsupported type for column {name!r}: {col_type!r}")
    upper = " ".join(rest.upper().split())
    is_pk = bool(re.search(r"\bPRIMARY KEY\b", upper))
    nullable = not (is_pk or re.search(r"\bNOT NULL\b", upper))
    dm = _DEFAULT.search(rest)
    default = " ".join(dm.group(1).split()) if dm else None
    fk = None
    rm = _INLINE_REF.search(rest)
    if rm:
        fk = ForeignKey((name,), _ident(rm.group(1)), _ident_list(rm.group(2)))
    is_unique = bool(re.search(r"\bUNIQUE\b", upper))
    return Column(name, col_type, nullable, default), is_pk, fk, is_unique


def _parse_create_table(name_raw: str, body: str) -> tuple[Table, list[Index]]:
    name = _ident(name_raw)
    columns: list[Column] = []
    primary: list[str] = []
    fks: list[ForeignKey] = []
    indexes: list[Index] = []
    items = _split_top_level(body)
    if not body.strip() or any(not i for i in items):
        raise SchemaParseError(f"table {name!r} has an empty definition")
    for item in items:
        tm = _TABLE_CONSTRAINT.match(item)
        if tm:
            kind = " ".join(tm.group(1).upper().split())
            tail = tm.group(2).strip()
            if kind == "PRIMARY KEY":
                primary.append(tail)
            elif kind == "UNIQUE":
                cols = _ident_list(tail)
                indexes.append(Index(f"{name}_{'_'.join(cols)}_key", name, cols, True))
            else:
                rm = _REF_CLAUSE.match(tail)
                if not rm:
                    raise SchemaParseError(f"malformed foreign key in table {name!r}: {item!r}")
                fks.append(ForeignKey(_ident_list(rm.group(1)), _ident(rm.group(2)), _ident_list(rm.group(3))))
            continue
        col, is_pk, fk, is_unique = _parse_column(item)
        if any(c.name == col.name for c in columns):
            raise DuplicateNameError(f"duplicate column {col.name!r} in table {name!r}")
        columns.append(col)
        if is_pk:
            primary.append(f"({col.name})")
        if fk:
            fks.append(fk)
        if is_unique:
            indexes.append(Index(f"{name}_{col.name}_key", name, (col.name,), True))
    if not columns:
        raise SchemaParseError(f"table {name!r} has no columns")
    pk: tuple[str, ...] = ()
    if primary:
        if len(primary) > 1:
            raise SchemaParseError(f"table {name!r} declares more than one primary key")
        pk = _ident_list(primary[0])
        col_names = {c.name for c in columns}
        for pc in pk:
            if pc not in col_names:
                raise SchemaParseError(f"primary key of {name!r} names unknown column {pc!r}")
    colset = {c.name for c in columns}
    for fk in fks:
        for fc in fk.columns:
            if fc not in colset:
                raise InvalidForeignKeyError(f"foreign key in {name!r} names unknown column {fc!r}")
    return Table(name, tuple(columns), pk, tuple(fks)), indexes


def _parse_create_index(unique: bool, name_raw: str, table_raw: str, cols_raw: str) -> Index:
    cols = _ident_list(cols_raw)
    return Index(_ident(name_raw), _ident(table_raw), cols, bool(unique))


def parse_schema(sql: object) -> Schema:
    """Parse DDL text into a validated :class:`Schema`.

    Raises:
        TypeError: When ``sql`` is not a string.
        SchemaParseError: For malformed or unsupported statements.
        DuplicateNameError: For duplicate table, column or index names.
        InvalidForeignKeyError: For foreign keys with unknown targets.
    """
    if not isinstance(sql, str):
        raise TypeError("sql must be a string")
    tables: dict[str, Table] = {}
    indexes: dict[str, Index] = {}
    pending_indexes: list[Index] = []
    for stmt in _split_statements(_strip_comments(sql)):
        norm = " ".join(stmt.split())
        if re.match(r"^CREATE\s+TABLE\b", norm, re.I):
            m = _CREATE_TABLE.match(stmt.strip())
            if not m:
                raise SchemaParseError(f"malformed CREATE TABLE: {norm[:80]!r}")
            table, table_indexes = _parse_create_table(m.group(1), m.group(2))
            if table.name in tables:
                raise DuplicateNameError(f"duplicate table {table.name!r}")
            tables[table.name] = table
            pending_indexes.extend(table_indexes)
        elif re.match(r"^CREATE\s+(UNIQUE\s+)?INDEX\b", norm, re.I):
            m = _CREATE_INDEX.match(stmt.strip())
            if not m:
                raise SchemaParseError(f"malformed CREATE INDEX: {norm[:80]!r}")
            pending_indexes.append(_parse_create_index(m.group(1), m.group(2), m.group(3), m.group(4)))
        else:
            raise SchemaParseError(f"unsupported statement: {norm[:80]!r}")

    for idx in pending_indexes:
        if idx.name in indexes:
            raise DuplicateNameError(f"duplicate index {idx.name!r}")
        if idx.table not in tables:
            raise SchemaParseError(f"index {idx.name!r} references unknown table {idx.table!r}")
        known = {c.name for c in tables[idx.table].columns}
        for col in idx.columns:
            if col not in known:
                raise SchemaParseError(f"index {idx.name!r} names unknown column {col!r}")
        indexes[idx.name] = idx

    for table in tables.values():
        for fk in table.foreign_keys:
            target = tables.get(fk.ref_table)
            if target is None:
                raise InvalidForeignKeyError(
                    f"foreign key in {table.name!r} references unknown table {fk.ref_table!r}"
                )
            if len(fk.columns) != len(fk.ref_columns):
                raise InvalidForeignKeyError(f"foreign key in {table.name!r} has mismatched column counts")
            for rc in fk.ref_columns:
                if target.column(rc) is None:
                    raise InvalidForeignKeyError(
                        f"foreign key in {table.name!r} references unknown column {fk.ref_table}.{rc}"
                    )
    return Schema(tables=tables, indexes=indexes)
