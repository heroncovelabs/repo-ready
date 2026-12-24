"""Parse SQL DDL into a normalized, validated table/column/index/constraint model.

:func:`parseSchema` reads a script of ``CREATE TABLE`` and
``CREATE [UNIQUE] INDEX`` statements (PostgreSQL flavoured) and returns a
:class:`Schema`. Normalization makes equivalent definitions compare equal:

- unquoted identifiers are lower-cased, quoted ones (``"x"``, ```x```,
  ``[x]``) keep their case;
- types are upper-cased with common aliases folded (``int`` becomes
  ``INTEGER``, ``decimal(10, 2)`` becomes ``NUMERIC(10, 2)``);
- column-level ``PRIMARY KEY``, ``UNIQUE`` and ``REFERENCES`` clauses become
  table constraints, unnamed constraints get PostgreSQL-style names
  (``users_pkey``, ``users_email_key``, ``orders_user_id_fkey``) and a
  ``REFERENCES`` clause without columns targets the referenced primary key;
- tables, constraints and indexes are sorted by name; columns keep their
  declaration order.

Anything the parser does not understand raises :class:`DdlParseError`, and
the parsed schema is checked by :func:`validateSchema`, which raises
:class:`SchemaValidationError` with one of ``VALIDATION_CODES``. Only the
Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import NamedTuple

__all__ = [
    "CONSTRAINT_KINDS",
    "FOREIGN_KEY",
    "PRIMARY_KEY",
    "UNIQUE",
    "VALIDATION_CODES",
    "Column",
    "Constraint",
    "DdlParseError",
    "Index",
    "Schema",
    "SchemaError",
    "SchemaValidationError",
    "Table",
    "parseSchema",
    "quoteIdentifier",
    "validateSchema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY)

VALIDATION_CODES = (
    "duplicate_table",
    "duplicate_column",
    "duplicate_constraint",
    "duplicate_primary_key",
    "duplicate_index",
    "unknown_table",
    "unknown_column",
    "invalid_foreign_key",
)


class SchemaError(ValueError):
    """Base class for every error raised while building a schema."""


class DdlParseError(SchemaError):
    """The DDL text is malformed or uses an unsupported construct."""


class SchemaValidationError(SchemaError):
    """The schema is structurally invalid; ``code`` is one of ``VALIDATION_CODES``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


_SIMPLE_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_$]*")
_RESERVED = frozenset(
    {
        "ALL", "AND", "AS", "CHECK", "COLUMN", "CONSTRAINT", "CREATE", "DEFAULT", "FOREIGN", "FROM",
        "GROUP", "INDEX", "KEY", "NOT", "NULL", "ON", "OR", "ORDER", "PRIMARY", "REFERENCES",
        "SELECT", "TABLE", "TO", "UNIQUE", "USER", "WHERE",
    }
)


def quoteIdentifier(name: str) -> str:
    """Return ``name`` as SQL, double-quoted only when it would not round-trip bare."""
    if _SIMPLE_IDENTIFIER.fullmatch(name) and name.upper() not in _RESERVED:
        return name
    return '"' + name.replace('"', '""') + '"'


def _column_list(names: tuple[str, ...]) -> str:
    return "(" + ", ".join(quoteIdentifier(name) for name in names) + ")"


@dataclass(frozen=True)
class Column:
    """A table column; ``default`` is the normalized default expression."""

    name: str
    type: str
    nullable: bool = True
    default: str | None = None

    def to_sql(self) -> str:
        parts = [quoteIdentifier(self.name), self.type]
        if not self.nullable:
            parts.append("NOT NULL")
        if self.default is not None:
            parts.append(f"DEFAULT {self.default}")
        return " ".join(parts)


@dataclass(frozen=True)
class Constraint:
    """A primary key, unique or foreign key constraint (``kind`` is in ``CONSTRAINT_KINDS``).

    ``ref_table``, ``ref_columns``, ``on_delete`` and ``on_update`` only
    apply to foreign keys; the referential actions are ``None`` for the
    default ``NO ACTION``.
    """

    name: str
    kind: str
    columns: tuple[str, ...]
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None

    def to_sql(self) -> str:
        head = f"CONSTRAINT {quoteIdentifier(self.name)}"
        if self.kind == PRIMARY_KEY:
            return f"{head} PRIMARY KEY {_column_list(self.columns)}"
        if self.kind == UNIQUE:
            return f"{head} UNIQUE {_column_list(self.columns)}"
        sql = (
            f"{head} FOREIGN KEY {_column_list(self.columns)} "
            f"REFERENCES {quoteIdentifier(self.ref_table or '')} {_column_list(self.ref_columns)}"
        )
        if self.on_delete:
            sql += f" ON DELETE {self.on_delete}"
        if self.on_update:
            sql += f" ON UPDATE {self.on_update}"
        return sql


@dataclass(frozen=True)
class Index:
    """A named index on ``table``; ``descending`` lists the columns sorted ``DESC``."""

    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False
    descending: tuple[str, ...] = ()

    def to_sql(self) -> str:
        keys = ", ".join(
            quoteIdentifier(column) + (" DESC" if column in self.descending else "") for column in self.columns
        )
        unique = "UNIQUE " if self.unique else ""
        return f"CREATE {unique}INDEX {quoteIdentifier(self.name)} ON {quoteIdentifier(self.table)} ({keys});"


@dataclass(frozen=True)
class Table:
    """A table with its columns (declaration order) and constraints (sorted by name)."""

    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    def constraint(self, name: str) -> Constraint | None:
        return next((constraint for constraint in self.constraints if constraint.name == name), None)

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    @property
    def primary_key(self) -> Constraint | None:
        return next((constraint for constraint in self.constraints if constraint.kind == PRIMARY_KEY), None)

    def to_sql(self, foreign_keys: bool = True) -> str:
        """Return the ``CREATE TABLE`` statement, optionally without foreign keys."""
        elements = [column.to_sql() for column in self.columns]
        elements += [
            constraint.to_sql()
            for constraint in self.constraints
            if foreign_keys or constraint.kind != FOREIGN_KEY
        ]
        return f"CREATE TABLE {quoteIdentifier(self.name)} ({', '.join(elements)});"


@dataclass(frozen=True)
class Schema:
    """A set of tables and indexes, each sorted by name."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)

    def index(self, name: str) -> Index | None:
        return next((index for index in self.indexes if index.name == name), None)


class _Token(NamedTuple):
    kind: str
    value: str


_TOKEN_RE = re.compile(
    r"""
      (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    | (?P<quoted>"(?:[^"]|"")+"|`[^`]+`|\[[^\]]+\])
    | (?P<string>'(?:[^']|'')*')
    | (?P<number>-?\d+(?:\.\d+)?)
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<punct>[(),;])
    | (?P<operator>[-+*/%<>=!|:&~^.]+)
    """,
    re.VERBOSE | re.DOTALL,
)

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT2": "SMALLINT",
    "INT4": "INTEGER",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "DECIMAL": "NUMERIC",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "CHARACTER VARYING": "VARCHAR",
}

# Words that end a column type inside a column definition (CHECK is rejected as unsupported).
_COLUMN_KEYWORDS = frozenset({"CHECK", "CONSTRAINT", "NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES"})
_TABLE_CONSTRAINT_KEYWORDS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN"})


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None:
            raise DdlParseError(f"unexpected character {text[position]!r} at offset {position}")
        position = match.end()
        kind = match.lastgroup or ""
        if kind == "space":
            continue
        value = match.group()
        if kind == "quoted":
            value = value[1:-1].replace('""', '"') if value[0] == '"' else value[1:-1]
        tokens.append(_Token(kind, value))
    return tokens


def _render(tokens: list[_Token]) -> str:
    """Render expression tokens canonically: adjacent atoms spaced, punctuation tight."""
    out = ""
    previous: _Token | None = None
    for token in tokens:
        if previous is not None and (
            previous.value == "," or (previous.kind not in ("punct", "operator") and token.kind not in ("punct", "operator"))
        ):
            out += " "
        if token.kind == "word":
            out += token.value.upper()
        elif token.kind == "quoted":
            out += quoteIdentifier(token.value)
        else:
            out += token.value
        previous = token
    return out


class _StatementParser:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.position = 0

    def peek(self) -> _Token | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def peek_keyword(self) -> str | None:
        token = self.peek()
        return token.value.upper() if token is not None and token.kind == "word" else None

    def next(self) -> _Token:
        token = self.peek()
        if token is None:
            raise DdlParseError("unexpected end of statement")
        self.position += 1
        return token

    def accept_keyword(self, *words: str) -> bool:
        start = self.position
        for word in words:
            if self.peek_keyword() != word:
                self.position = start
                return False
            self.position += 1
        return True

    def expect_keyword(self, *words: str) -> None:
        if not self.accept_keyword(*words):
            found = self.peek()
            raise DdlParseError(f"expected {' '.join(words)}, found {found.value if found else 'end of statement'!r}")

    def accept_punct(self, value: str) -> bool:
        token = self.peek()
        if token is not None and token.kind == "punct" and token.value == value:
            self.position += 1
            return True
        return False

    def expect_punct(self, value: str) -> None:
        if not self.accept_punct(value):
            found = self.peek()
            raise DdlParseError(f"expected {value!r}, found {found.value if found else 'end of statement'!r}")

    def expect_end(self) -> None:
        token = self.peek()
        if token is not None:
            raise DdlParseError(f"unexpected {token.value!r} at end of statement")

    def identifier(self) -> str:
        token = self.next()
        if token.kind == "word":
            return token.value.lower()
        if token.kind == "quoted":
            return token.value
        raise DdlParseError(f"expected an identifier, found {token.value!r}")

    def identifier_list(self) -> tuple[str, ...]:
        self.expect_punct("(")
        names = [self.identifier()]
        while self.accept_punct(","):
            names.append(self.identifier())
        self.expect_punct(")")
        return tuple(names)

    def group(self) -> list[_Token]:
        """Consume a balanced parenthesized group and return its tokens."""
        start = self.position
        self.expect_punct("(")
        depth = 1
        while depth:
            token = self.next()
            if token.kind == "punct":
                depth += {"(": 1, ")": -1}.get(token.value, 0)
        return self.tokens[start : self.position]

    # CREATE TABLE ------------------------------------------------------

    def create_table(self) -> Table:
        self.accept_keyword("IF", "NOT", "EXISTS")
        name = self.identifier()
        self.expect_punct("(")
        columns: list[Column] = []
        constraints: list[Constraint] = []
        while True:
            if self.peek_keyword() in _TABLE_CONSTRAINT_KEYWORDS:
                constraints.append(self.table_constraint(name))
            else:
                columns.append(self.column(name, constraints))
            if not self.accept_punct(","):
                break
        self.expect_punct(")")
        self.expect_end()
        if not columns:
            raise DdlParseError(f"table {name!r} declares no columns")
        key_columns = {column for c in constraints if c.kind == PRIMARY_KEY for column in c.columns}
        columns = [replace(column, nullable=False) if column.name in key_columns else column for column in columns]
        return Table(name, tuple(columns), tuple(sorted(constraints, key=lambda c: c.name)))

    def column(self, table: str, constraints: list[Constraint]) -> Column:
        name = self.identifier()
        column_type = self.column_type()
        nullable = True
        default = None
        while self.peek() is not None and self.peek().kind != "punct":
            constraint_name = self.identifier() if self.accept_keyword("CONSTRAINT") else None
            if self.accept_keyword("NOT", "NULL"):
                nullable = False
            elif self.accept_keyword("NULL"):
                nullable = True
            elif self.accept_keyword("DEFAULT"):
                default = self.default_expression()
            elif self.accept_keyword("PRIMARY", "KEY"):
                constraints.append(Constraint(constraint_name or f"{table}_pkey", PRIMARY_KEY, (name,)))
            elif self.accept_keyword("UNIQUE"):
                constraints.append(Constraint(constraint_name or f"{table}_{name}_key", UNIQUE, (name,)))
            elif self.accept_keyword("REFERENCES"):
                constraints.append(self.references(constraint_name or f"{table}_{name}_fkey", (name,)))
            else:
                raise DdlParseError(f"unsupported clause {self.peek().value!r} in column {table}.{name}")
        return Column(name, column_type, nullable, default)

    def column_type(self) -> str:
        words: list[str] = []
        while self.peek_keyword() is not None and self.peek_keyword() not in _COLUMN_KEYWORDS:
            words.append(self.next().value.upper())
        if not words:
            raise DdlParseError("expected a column type")
        base = _TYPE_ALIASES.get(" ".join(words), " ".join(words))
        token = self.peek()
        if token is not None and token.kind == "punct" and token.value == "(":
            return base + _render(self.group())
        return base

    def default_expression(self) -> str:
        tokens = self.default_term()
        while self.peek() is not None and self.peek().kind == "operator":
            tokens.append(self.next())
            tokens += self.default_term()
        return _render(tokens)

    def default_term(self) -> list[_Token]:
        token = self.peek()
        if token is None:
            raise DdlParseError("expected a default expression")
        if token.kind == "punct" and token.value == "(":
            return self.group()
        if token.kind not in ("word", "quoted", "string", "number"):
            raise DdlParseError(f"unsupported default expression starting at {token.value!r}")
        tokens = [self.next()]
        following = self.peek()
        if token.kind == "word" and following is not None and following.value == "(":
            tokens += self.group()
        return tokens

    def references(self, name: str, columns: tuple[str, ...]) -> Constraint:
        ref_table = self.identifier()
        token = self.peek()
        ref_columns = self.identifier_list() if token is not None and token.value == "(" else ()
        actions: dict[str, str | None] = {}
        while self.accept_keyword("ON"):
            event = self.peek_keyword()
            if event not in ("DELETE", "UPDATE") or event in actions:
                raise DdlParseError(f"unsupported ON clause in foreign key {name!r}")
            self.next()
            actions[event] = self.referential_action()
        return Constraint(name, FOREIGN_KEY, columns, ref_table, ref_columns, actions.get("DELETE"), actions.get("UPDATE"))

    def referential_action(self) -> str | None:
        for words in (("CASCADE",), ("RESTRICT",), ("SET", "NULL"), ("SET", "DEFAULT"), ("NO", "ACTION")):
            if self.accept_keyword(*words):
                return None if words == ("NO", "ACTION") else " ".join(words)
        raise DdlParseError("expected a referential action")

    def table_constraint(self, table: str) -> Constraint:
        name = self.identifier() if self.accept_keyword("CONSTRAINT") else None
        if self.accept_keyword("PRIMARY", "KEY"):
            return Constraint(name or f"{table}_pkey", PRIMARY_KEY, self.identifier_list())
        if self.accept_keyword("UNIQUE"):
            columns = self.identifier_list()
            return Constraint(name or f"{table}_{'_'.join(columns)}_key", UNIQUE, columns)
        self.expect_keyword("FOREIGN", "KEY")
        columns = self.identifier_list()
        self.expect_keyword("REFERENCES")
        return self.references(name or f"{table}_{'_'.join(columns)}_fkey", columns)

    # CREATE INDEX ------------------------------------------------------

    def create_index(self, unique: bool) -> Index:
        self.accept_keyword("IF", "NOT", "EXISTS")
        if self.peek_keyword() == "ON":
            raise DdlParseError("indexes must be named")
        name = self.identifier()
        self.expect_keyword("ON")
        table = self.identifier()
        self.expect_punct("(")
        columns: list[str] = []
        descending: list[str] = []
        while True:
            column = self.identifier()
            columns.append(column)
            if self.accept_keyword("DESC"):
                descending.append(column)
            else:
                self.accept_keyword("ASC")
            if not self.accept_punct(","):
                break
        self.expect_punct(")")
        self.expect_end()
        return Index(name, table, tuple(columns), unique, tuple(descending))


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = [[]]
    for token in tokens:
        if token == _Token("punct", ";"):
            statements.append([])
        else:
            statements[-1].append(token)
    return [statement for statement in statements if statement]


def _resolve_references(tables: list[Table]) -> list[Table]:
    """Point foreign keys declared without columns at the referenced primary key."""
    primary_keys = {table.name: table.primary_key for table in tables}
    resolved = []
    for table in tables:
        constraints = []
        for constraint in table.constraints:
            target_key = primary_keys.get(constraint.ref_table or "")
            if constraint.kind == FOREIGN_KEY and not constraint.ref_columns and target_key is not None:
                constraint = replace(constraint, ref_columns=target_key.columns)
            constraints.append(constraint)
        resolved.append(replace(table, constraints=tuple(constraints)))
    return resolved


def parseSchema(ddl: str) -> Schema:
    """Parse the ``ddl`` script into a validated, normalized :class:`Schema`.

    Raises:
        TypeError: When ``ddl`` is not a string.
        DdlParseError: When a statement is malformed or unsupported.
        SchemaValidationError: When the parsed schema fails :func:`validateSchema`.
    """
    if not isinstance(ddl, str):
        raise TypeError("ddl must be a string")
    tables: list[Table] = []
    indexes: list[Index] = []
    for tokens in _split_statements(_tokenize(ddl)):
        parser = _StatementParser(tokens)
        parser.expect_keyword("CREATE")
        if parser.accept_keyword("TABLE"):
            tables.append(parser.create_table())
        elif parser.accept_keyword("UNIQUE", "INDEX"):
            indexes.append(parser.create_index(unique=True))
        elif parser.accept_keyword("INDEX"):
            indexes.append(parser.create_index(unique=False))
        else:
            found = parser.peek()
            raise DdlParseError(f"unsupported statement CREATE {found.value if found else ''}".rstrip())
    schema = Schema(
        tuple(sorted(_resolve_references(tables), key=lambda table: table.name)),
        tuple(sorted(indexes, key=lambda index: index.name)),
    )
    validateSchema(schema)
    return schema


def _check_columns(table: Table, columns: tuple[str, ...], owner: str) -> None:
    for column in columns:
        if table.column(column) is None:
            raise SchemaValidationError("unknown_column", f"{owner} references unknown column {table.name}.{column}")


def _check_foreign_key(schema: Schema, table: Table, constraint: Constraint) -> None:
    label = f"foreign key {constraint.name!r} on table {table.name!r}"
    target = schema.table(constraint.ref_table or "")
    if target is None:
        raise SchemaValidationError("invalid_foreign_key", f"{label} references unknown table {constraint.ref_table!r}")
    if not constraint.ref_columns:
        raise SchemaValidationError("invalid_foreign_key", f"{label} references table {target.name!r} without a primary key")
    if len(constraint.ref_columns) != len(constraint.columns):
        raise SchemaValidationError("invalid_foreign_key", f"{label} has a different number of local and referenced columns")
    for column in constraint.ref_columns:
        if target.column(column) is None:
            raise SchemaValidationError("invalid_foreign_key", f"{label} references unknown column {target.name}.{column}")
    keys = {frozenset(c.columns) for c in target.constraints if c.kind in (PRIMARY_KEY, UNIQUE)}
    keys |= {frozenset(index.columns) for index in schema.indexes if index.table == target.name and index.unique}
    if frozenset(constraint.ref_columns) not in keys:
        raise SchemaValidationError(
            "invalid_foreign_key", f"{label} references columns of {target.name!r} that are not a primary key or unique"
        )


def validateSchema(schema: Schema) -> None:
    """Raise :class:`SchemaValidationError` for the first structural problem in ``schema``.

    Checks, in order: duplicate table names; per table, duplicate column
    names, duplicate constraint names, more than one primary key and
    constraints on unknown columns; duplicate index names and indexes on
    unknown tables or columns; finally that every foreign key targets an
    existing table whose referenced columns exist and form a primary key,
    unique constraint or unique index.
    """
    table_names: set[str] = set()
    for table in schema.tables:
        if table.name in table_names:
            raise SchemaValidationError("duplicate_table", f"table {table.name!r} is defined more than once")
        table_names.add(table.name)
        column_names: set[str] = set()
        for column in table.columns:
            if column.name in column_names:
                raise SchemaValidationError("duplicate_column", f"column {table.name}.{column.name} is defined more than once")
            column_names.add(column.name)
        constraint_names: set[str] = set()
        for constraint in table.constraints:
            if constraint.name in constraint_names:
                raise SchemaValidationError(
                    "duplicate_constraint", f"constraint {constraint.name!r} is defined more than once on table {table.name!r}"
                )
            constraint_names.add(constraint.name)
            _check_columns(table, constraint.columns, f"constraint {constraint.name!r}")
        if sum(constraint.kind == PRIMARY_KEY for constraint in table.constraints) > 1:
            raise SchemaValidationError("duplicate_primary_key", f"table {table.name!r} declares more than one primary key")

    index_names: set[str] = set()
    for index in schema.indexes:
        if index.name in index_names:
            raise SchemaValidationError("duplicate_index", f"index {index.name!r} is defined more than once")
        index_names.add(index.name)
        table = schema.table(index.table)
        if table is None:
            raise SchemaValidationError("unknown_table", f"index {index.name!r} is on unknown table {index.table!r}")
        _check_columns(table, index.columns, f"index {index.name!r}")

    for table in schema.tables:
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                _check_foreign_key(schema, table, constraint)
