"""Structured DDL parser and normalized SQL schema model.

:func:`parse_schema` turns a string of ``CREATE TABLE`` / ``CREATE INDEX``
statements into an immutable :class:`Schema` made of :class:`Table`,
:class:`Column`, :class:`Constraint` and :class:`Index` records.  The
supported subset is deliberately small and anything outside it raises
:class:`DDLParseError` instead of being silently skipped:

- ``CREATE TABLE [IF NOT EXISTS] name (...)`` with column definitions
  (``NOT NULL``, ``NULL``, ``DEFAULT expr``, ``PRIMARY KEY``, ``UNIQUE``,
  ``REFERENCES t (cols)``, optionally prefixed by ``CONSTRAINT name``) and
  table constraints (``PRIMARY KEY``, ``UNIQUE``, ``FOREIGN KEY``).
- ``CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table (cols)``.
- ``--`` and ``/* */`` comments.

Normalization makes schemas comparable: identifiers (quoted or not) are
lower-cased, type names are upper-cased with common synonyms folded
(``INT`` -> ``INTEGER``, ``BOOL`` -> ``BOOLEAN``, ...), ``DEFAULT``
expressions are re-rendered from tokens, primary-key columns become
``NOT NULL`` and unnamed constraints receive PostgreSQL-style names
(``<table>_pkey``, ``<table>_<cols>_key``, ``<table>_<cols>_fkey``).
Tables, indexes and constraints are sorted by name; columns keep their
declared order.

:func:`build_schema` validates the model and fails closed with a typed
:class:`SchemaValidationError` on duplicate tables, columns, indexes or
constraints, unknown columns and invalid foreign-key targets.  Only the
Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import NamedTuple

__all__ = [
    "CONSTRAINT_KINDS",
    "FOREIGN_KEY",
    "PRIMARY_KEY",
    "UNIQUE",
    "Column",
    "Constraint",
    "DDLParseError",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "build_schema",
    "parse_schema",
    "split_type",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY)


class DDLParseError(ValueError):
    """Raised when DDL text uses syntax outside the supported subset."""


class SchemaValidationError(ValueError):
    """Raised when a schema model is structurally invalid.

    ``code`` is one of ``duplicate_table``, ``duplicate_column``,
    ``duplicate_index``, ``duplicate_constraint``, ``multiple_primary_keys``,
    ``unknown_table``, ``unknown_column`` or ``invalid_foreign_key``.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _column_list(columns: tuple[str, ...]) -> str:
    return f"({', '.join(columns)})"


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    nullable: bool = True
    default: str | None = None

    def to_sql(self) -> str:
        parts = [self.name, self.type]
        if not self.nullable:
            parts.append("NOT NULL")
        if self.default is not None:
            parts.append(f"DEFAULT {self.default}")
        return " ".join(parts)


@dataclass(frozen=True)
class Constraint:
    name: str
    kind: str
    columns: tuple[str, ...]
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()

    def to_sql(self) -> str:
        columns = _column_list(self.columns)
        if self.kind == PRIMARY_KEY:
            body = f"PRIMARY KEY {columns}"
        elif self.kind == UNIQUE:
            body = f"UNIQUE {columns}"
        else:
            body = f"FOREIGN KEY {columns} REFERENCES {self.ref_table} {_column_list(self.ref_columns)}"
        return f"CONSTRAINT {self.name} {body}"


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False

    def to_sql(self) -> str:
        unique = "UNIQUE " if self.unique else ""
        return f"CREATE {unique}INDEX {self.name} ON {self.table} {_column_list(self.columns)};"


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    def foreign_keys(self) -> tuple[Constraint, ...]:
        return tuple(c for c in self.constraints if c.kind == FOREIGN_KEY)

    def to_sql(self, include_foreign_keys: bool = True) -> str:
        items = [column.to_sql() for column in self.columns]
        items += [
            constraint.to_sql()
            for constraint in self.constraints
            if include_foreign_keys or constraint.kind != FOREIGN_KEY
        ]
        return f"CREATE TABLE {self.name} ({', '.join(items)});"


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)

    def index(self, name: str) -> Index | None:
        return next((index for index in self.indexes if index.name == name), None)


# ---------------------------------------------------------------------------
# Validation


def build_schema(tables: Iterable[Table], indexes: Iterable[Index] = ()) -> Schema:
    """Validate ``tables`` and ``indexes`` and return a normalized :class:`Schema`."""
    by_name: dict[str, Table] = {}
    for table in tables:
        if table.name in by_name:
            raise SchemaValidationError("duplicate_table", f"table {table.name!r} is defined more than once")
        _validate_table(table)
        by_name[table.name] = table
    for table in by_name.values():
        for constraint in table.foreign_keys():
            _validate_foreign_key(table, constraint, by_name)

    index_list = tuple(indexes)
    seen_indexes: set[str] = set()
    for index in index_list:
        if index.name in seen_indexes:
            raise SchemaValidationError("duplicate_index", f"index {index.name!r} is defined more than once")
        seen_indexes.add(index.name)
        target = by_name.get(index.table)
        if target is None:
            raise SchemaValidationError(
                "unknown_table", f"index {index.name!r} references unknown table {index.table!r}"
            )
        _require_columns(target, index.columns, f"index {index.name!r}")

    normalized = tuple(
        replace(table, constraints=tuple(sorted(table.constraints, key=lambda c: c.name)))
        for table in sorted(by_name.values(), key=lambda t: t.name)
    )
    return Schema(normalized, tuple(sorted(index_list, key=lambda i: i.name)))


def _validate_table(table: Table) -> None:
    seen_columns: set[str] = set()
    for column in table.columns:
        if column.name in seen_columns:
            raise SchemaValidationError(
                "duplicate_column", f"column {column.name!r} is defined more than once in table {table.name!r}"
            )
        seen_columns.add(column.name)

    seen_constraints: set[str] = set()
    primary_keys = 0
    for constraint in table.constraints:
        if constraint.name in seen_constraints:
            raise SchemaValidationError(
                "duplicate_constraint",
                f"constraint {constraint.name!r} is defined more than once in table {table.name!r}",
            )
        seen_constraints.add(constraint.name)
        primary_keys += constraint.kind == PRIMARY_KEY
        _require_columns(table, constraint.columns, f"constraint {constraint.name!r}")
    if primary_keys > 1:
        raise SchemaValidationError("multiple_primary_keys", f"table {table.name!r} declares more than one primary key")


def _require_columns(table: Table, columns: tuple[str, ...], owner: str) -> None:
    for name in columns:
        if table.column(name) is None:
            raise SchemaValidationError(
                "unknown_column", f"{owner} references unknown column {name!r} in table {table.name!r}"
            )


def _validate_foreign_key(table: Table, constraint: Constraint, tables: dict[str, Table]) -> None:
    owner = f"foreign key {constraint.name!r} on table {table.name!r}"
    target = tables.get(constraint.ref_table or "")
    if target is None:
        raise SchemaValidationError("invalid_foreign_key", f"{owner} references unknown table {constraint.ref_table!r}")
    if len(constraint.ref_columns) != len(constraint.columns):
        raise SchemaValidationError(
            "invalid_foreign_key", f"{owner} has {len(constraint.columns)} column(s) but references "
            f"{len(constraint.ref_columns)}"
        )
    for name in constraint.ref_columns:
        if target.column(name) is None:
            raise SchemaValidationError(
                "invalid_foreign_key", f"{owner} references unknown column {name!r} in table {target.name!r}"
            )


# ---------------------------------------------------------------------------
# Tokenizer and parser


class _Token(NamedTuple):
    kind: str
    text: str


_TOKEN_RE = re.compile(
    r"""
      (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    | (?P<string>'(?:[^']|'')*')
    | (?P<quoted>"(?:[^"]|"")+"|`[^`]+`|\[[^\]]+\])
    | (?P<number>\d+(?:\.\d+)?)
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<punct>[(),;.])
    | (?P<op>[^\s\w'"`\[\](),;.]+)
    """,
    re.VERBOSE | re.DOTALL,
)

_ATOM_KINDS = frozenset({"word", "quoted", "string", "number"})

# Keywords that end a column type and start a column constraint.
_COLUMN_KEYWORDS = frozenset(
    {"CONSTRAINT", "NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK", "COLLATE", "GENERATED"}
)

_TYPE_SYNONYMS = {
    "INT": "INTEGER",
    "INT2": "SMALLINT",
    "INT4": "INTEGER",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "CHARACTER VARYING": "VARCHAR",
    "DECIMAL": "NUMERIC",
    "DOUBLE": "DOUBLE PRECISION",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
}


def split_type(type_name: str) -> tuple[str, tuple[int, ...]]:
    """Split a normalized type such as ``NUMERIC(10,2)`` into ``("NUMERIC", (10, 2))``."""
    base, _, args = type_name.partition("(")
    if not args:
        return base, ()
    return base, tuple(int(arg) for arg in args.rstrip(")").split(","))


def _tokenize(sql: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(sql):
        match = _TOKEN_RE.match(sql, pos)
        if match is None:
            raise DDLParseError(f"unexpected character {sql[pos]!r} at offset {pos}")
        if match.lastgroup != "space":
            tokens.append(_Token(match.lastgroup or "", match.group()))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def at_end(self) -> bool:
        return self._pos >= len(self._tokens)

    def peek(self) -> _Token | None:
        return None if self.at_end() else self._tokens[self._pos]

    def peek_word(self) -> str | None:
        token = self.peek()
        return token.text.upper() if token is not None and token.kind == "word" else None

    def at_punct(self, char: str) -> bool:
        return self.peek() == _Token("punct", char)

    def error(self, message: str) -> DDLParseError:
        token = self.peek()
        found = "end of input" if token is None else repr(token.text)
        return DDLParseError(f"{message} (found {found} at token {self._pos})")

    def advance(self) -> _Token:
        token = self.peek()
        if token is None:
            raise self.error("unexpected end of input")
        self._pos += 1
        return token

    def accept_words(self, *words: str) -> bool:
        window = self._tokens[self._pos : self._pos + len(words)]
        if len(window) != len(words):
            return False
        if any(token.kind != "word" or token.text.upper() != word for token, word in zip(window, words)):
            return False
        self._pos += len(words)
        return True

    def expect_words(self, *words: str) -> None:
        if not self.accept_words(*words):
            raise self.error(f"expected {' '.join(words)}")

    def expect_punct(self, char: str) -> None:
        if not self.at_punct(char):
            raise self.error(f"expected {char!r}")
        self._pos += 1

    def identifier(self) -> str:
        token = self.peek()
        if token is None or token.kind not in ("word", "quoted"):
            raise self.error("expected an identifier")
        self._pos += 1
        if token.kind == "word":
            return token.text.lower()
        inner = token.text[1:-1]
        if token.text[0] == '"':
            inner = inner.replace('""', '"')
        return inner.lower()

    def qualified_name(self) -> str:
        parts = [self.identifier()]
        while self.at_punct("."):
            self._pos += 1
            parts.append(self.identifier())
        return ".".join(parts)

    def identifier_list(self) -> tuple[str, ...]:
        self.expect_punct("(")
        names = [self.identifier()]
        while self.at_punct(","):
            self._pos += 1
            names.append(self.identifier())
        self.expect_punct(")")
        return tuple(names)


def parse_schema(ddl: str) -> Schema:
    """Parse ``ddl`` into a validated, normalized :class:`Schema`."""
    parser = _Parser(_tokenize(ddl))
    tables: list[Table] = []
    indexes: list[Index] = []
    while not parser.at_end():
        if parser.at_punct(";"):
            parser.advance()
            continue
        parser.expect_words("CREATE")
        if parser.accept_words("TABLE"):
            tables.append(_parse_table(parser))
        elif parser.peek_word() in ("UNIQUE", "INDEX"):
            indexes.append(_parse_index(parser))
        else:
            raise parser.error("expected TABLE or INDEX after CREATE")
        if not parser.at_end():
            parser.expect_punct(";")
    return build_schema(tables, indexes)


def _default_name(table: str, columns: tuple[str, ...], suffix: str) -> str:
    return "_".join((table.replace(".", "_"), *columns, suffix))


def _parse_table(parser: _Parser) -> Table:
    parser.accept_words("IF", "NOT", "EXISTS")
    name = parser.qualified_name()
    parser.expect_punct("(")
    columns: list[Column] = []
    constraints: list[Constraint] = []
    while True:
        if parser.peek_word() in ("CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN"):
            constraints.append(_parse_table_constraint(parser, name))
        else:
            column, inline = _parse_column(parser, name)
            columns.append(column)
            constraints.extend(inline)
        if parser.at_punct(")"):
            break
        parser.expect_punct(",")
    parser.expect_punct(")")

    key_columns = {col for c in constraints if c.kind == PRIMARY_KEY for col in c.columns}
    columns = [replace(c, nullable=False) if c.name in key_columns else c for c in columns]
    return Table(name, tuple(columns), tuple(constraints))


def _parse_table_constraint(parser: _Parser, table: str) -> Constraint:
    name = parser.identifier() if parser.accept_words("CONSTRAINT") else None
    if parser.accept_words("PRIMARY", "KEY"):
        return Constraint(name or _default_name(table, (), "pkey"), PRIMARY_KEY, parser.identifier_list())
    if parser.accept_words("UNIQUE"):
        columns = parser.identifier_list()
        return Constraint(name or _default_name(table, columns, "key"), UNIQUE, columns)
    if parser.accept_words("FOREIGN", "KEY"):
        return _parse_references(parser, table, parser.identifier_list(), name)
    raise parser.error("expected PRIMARY KEY, UNIQUE or FOREIGN KEY")


def _parse_references(parser: _Parser, table: str, columns: tuple[str, ...], name: str | None) -> Constraint:
    parser.expect_words("REFERENCES")
    ref_table = parser.qualified_name()
    ref_columns = parser.identifier_list()
    return Constraint(name or _default_name(table, columns, "fkey"), FOREIGN_KEY, columns, ref_table, ref_columns)


def _parse_column(parser: _Parser, table: str) -> tuple[Column, list[Constraint]]:
    name = parser.identifier()
    type_name = _parse_type(parser)
    nullable = True
    default: str | None = None
    constraints: list[Constraint] = []
    while not (parser.at_end() or parser.at_punct(",") or parser.at_punct(")")):
        constraint_name = parser.identifier() if parser.accept_words("CONSTRAINT") else None
        if parser.accept_words("NOT", "NULL"):
            nullable = False
        elif parser.accept_words("NULL"):
            nullable = True
        elif parser.accept_words("DEFAULT"):
            default = _parse_default(parser)
        elif parser.accept_words("PRIMARY", "KEY"):
            pkey = constraint_name or _default_name(table, (), "pkey")
            constraints.append(Constraint(pkey, PRIMARY_KEY, (name,)))
        elif parser.accept_words("UNIQUE"):
            constraints.append(Constraint(constraint_name or _default_name(table, (name,), "key"), UNIQUE, (name,)))
        elif parser.peek_word() == "REFERENCES":
            constraints.append(_parse_references(parser, table, (name,), constraint_name))
        else:
            raise parser.error(f"unsupported definition for column {name!r}")
    return Column(name, type_name, nullable, default), constraints


def _parse_type(parser: _Parser) -> str:
    words: list[str] = []
    while (word := parser.peek_word()) is not None and word not in _COLUMN_KEYWORDS:
        words.append(word)
        parser.advance()
    if not words:
        raise parser.error("expected a column type")
    base = " ".join(words)
    base = _TYPE_SYNONYMS.get(base, base)
    if not parser.at_punct("("):
        return base
    parser.advance()
    args: list[str] = []
    while True:
        token = parser.peek()
        if token is None or not token.text.isdigit():
            raise parser.error("expected an integer type argument")
        args.append(str(int(parser.advance().text)))
        if parser.at_punct(")"):
            break
        parser.expect_punct(",")
    parser.advance()
    return f"{base}({','.join(args)})"


def _parse_default(parser: _Parser) -> str:
    tokens: list[_Token] = []
    depth = 0
    while (token := parser.peek()) is not None:
        ends_item = token.kind == "punct" and token.text in ",);"
        if depth == 0 and ends_item:
            break
        if depth == 0 and tokens and token.kind == "word" and token.text.upper() in _COLUMN_KEYWORDS:
            break
        if token == _Token("punct", "("):
            depth += 1
        elif token == _Token("punct", ")"):
            depth -= 1
        tokens.append(parser.advance())
    if not tokens:
        raise parser.error("expected a DEFAULT expression")
    return _render_expression(tokens)


def _render_expression(tokens: list[_Token]) -> str:
    parts: list[str] = []
    previous = ""
    for token in tokens:
        if previous in _ATOM_KINDS and token.kind in _ATOM_KINDS:
            parts.append(" ")
        parts.append(token.text.upper() if token.kind == "word" else token.text)
        previous = token.kind
    return "".join(parts)


def _parse_index(parser: _Parser) -> Index:
    unique = parser.accept_words("UNIQUE")
    parser.expect_words("INDEX")
    parser.accept_words("IF", "NOT", "EXISTS")
    name = parser.qualified_name()
    parser.expect_words("ON")
    table = parser.qualified_name()
    return Index(name, table, parser.identifier_list(), unique)
