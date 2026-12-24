"""Parse ``CREATE TABLE`` / ``CREATE INDEX`` DDL into a normalized schema model.

Pure standard library.  :func:`parse_schema` turns DDL text into a
:class:`Schema` of :class:`Table`, :class:`Column`, :class:`Constraint` and
:class:`Index` values.  Supported statements:

- ``CREATE TABLE [IF NOT EXISTS] name (...)`` with column definitions
  (``NOT NULL``, ``NULL``, ``DEFAULT expr``, ``PRIMARY KEY``, ``UNIQUE``,
  ``REFERENCES t (cols) [ON DELETE|UPDATE action]``, ``CHECK (expr)``, each
  optionally preceded by ``CONSTRAINT name``) and table constraints
  (``PRIMARY KEY``, ``UNIQUE``, ``FOREIGN KEY ... REFERENCES``, ``CHECK``);
- ``CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table (col, ...)``.

Anything else raises :class:`DDLParseError`; the parser fails closed rather
than skipping DDL it does not understand.

Normalization makes equivalent DDL compare equal: unquoted identifiers are
lowercased (quoted identifiers keep their case), type names are uppercased
with common aliases folded (``INT`` -> ``INTEGER``, ``CHARACTER VARYING`` ->
``VARCHAR``, ``DECIMAL`` -> ``NUMERIC``, ...), expressions are re-rendered
from tokens with canonical spacing, unnamed constraints get PostgreSQL-style
names (``<table>_pkey``, ``<table>_<cols>_key``, ``<table>_<cols>_fkey``,
``<table>_check``) and tables, constraints and indexes are sorted by name.
Columns keep declaration order.

Constructing a :class:`Schema` validates it and raises
:class:`SchemaValidationError` (with a machine-readable ``code`` from
:data:`VALIDATION_CODES`) on duplicate table, column, constraint or index
names, references to unknown tables or columns, more than one primary key,
and foreign keys whose target table or columns do not exist or are not
covered by a primary key, unique constraint or unique index.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import NamedTuple

__all__ = [
    "CHECK",
    "CONSTRAINT_KINDS",
    "FOREIGN_KEY",
    "PRIMARY_KEY",
    "UNIQUE",
    "VALIDATION_CODES",
    "Column",
    "Constraint",
    "DDLParseError",
    "Index",
    "Schema",
    "SchemaError",
    "SchemaValidationError",
    "Table",
    "normalize_type",
    "parse_schema",
    "quote_ident",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"

#: Kinds of table constraint the model represents.
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY, CHECK)

#: ``code`` values carried by :class:`SchemaValidationError`.
VALIDATION_CODES = (
    "duplicate_table",
    "duplicate_column",
    "duplicate_constraint",
    "duplicate_index",
    "multiple_primary_keys",
    "unknown_table",
    "unknown_column",
    "invalid_foreign_key",
)

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
    "DECIMAL": "NUMERIC",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "TIMESTAMP WITHOUT TIME ZONE": "TIMESTAMP",
    "TIMESTAMP WITH TIME ZONE": "TIMESTAMPTZ",
}

# Words that end a column's type or ``DEFAULT`` expression.
_COLUMN_KEYWORDS = frozenset(
    {"CONSTRAINT", "NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK"}
)
# Words allowed after the first word of a multi-word type such as ``DOUBLE PRECISION``.
_TYPE_CONTINUATION_WORDS = frozenset({"PRECISION", "VARYING", "WITH", "WITHOUT", "TIME", "ZONE"})
_TABLE_CONSTRAINT_STARTS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"})
# Keywords followed by a space, not glued to "(" like a function name.
_SPACED_KEYWORDS = frozenset({"AND", "OR", "NOT", "IN", "IS", "LIKE", "BETWEEN", "EXISTS", "ANY", "ALL"})
_RESERVED_WORDS = frozenset(
    {"ALL", "AND", "CHECK", "COLUMN", "CONSTRAINT", "CREATE", "DEFAULT", "FOREIGN", "FROM", "GROUP",
     "INDEX", "KEY", "NOT", "NULL", "ON", "OR", "ORDER", "PRIMARY", "REFERENCES", "SELECT", "TABLE",
     "UNIQUE", "USER", "WHERE"}
)
_PLAIN_IDENT_RE = re.compile(r"[a-z_][a-z0-9_$]*")

_TOKEN_RE = re.compile(
    r"""
      (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    | (?P<string>'(?:[^']|'')*')
    | (?P<qident>"(?:[^"]|"")*"|`[^`]*`)
    | (?P<number>\d+(?:\.\d+)?)
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<punct>[(),;.])
    | (?P<op>::|<=|>=|<>|!=|\|\||[=<>+\-*/%])
    """,
    re.VERBOSE | re.DOTALL,
)


class SchemaError(ValueError):
    """Base class for every error raised while building a schema."""


class DDLParseError(SchemaError):
    """The DDL text is malformed or uses an unsupported construct."""


class SchemaValidationError(SchemaError):
    """The schema is structurally invalid; ``code`` is one of :data:`VALIDATION_CODES`."""

    def __init__(self, code: str, message: str, *, table: str | None = None, column: str | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.table = table
        self.column = column


def quote_ident(name: str) -> str:
    """Render ``name`` as an SQL identifier, double-quoting it only when needed."""
    if _PLAIN_IDENT_RE.fullmatch(name) and name.upper() not in _RESERVED_WORDS:
        return name
    return '"' + name.replace('"', '""') + '"'


def _column_list(columns: Iterable[str]) -> str:
    return "(" + ", ".join(quote_ident(column) for column in columns) + ")"


@dataclass(frozen=True)
class Column:
    """A table column; ``data_type`` is a normalized type such as ``VARCHAR(255)``."""

    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None

    def to_sql(self) -> str:
        sql = f"{quote_ident(self.name)} {self.data_type}"
        if not self.nullable:
            sql += " NOT NULL"
        if self.default is not None:
            sql += f" DEFAULT {self.default}"
        return sql


@dataclass(frozen=True)
class Constraint:
    """A named table constraint of one of :data:`CONSTRAINT_KINDS`.

    ``columns`` applies to every kind except ``check``, which uses
    ``expression``; ``ref_table``, ``ref_columns``, ``on_delete`` and
    ``on_update`` only apply to foreign keys.
    """

    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None

    def to_sql(self) -> str:
        prefix = f"CONSTRAINT {quote_ident(self.name)}"
        if self.kind == PRIMARY_KEY:
            return f"{prefix} PRIMARY KEY {_column_list(self.columns)}"
        if self.kind == UNIQUE:
            return f"{prefix} UNIQUE {_column_list(self.columns)}"
        if self.kind == CHECK:
            return f"{prefix} CHECK ({self.expression})"
        sql = (
            f"{prefix} FOREIGN KEY {_column_list(self.columns)} "
            f"REFERENCES {quote_ident(self.ref_table or '')} {_column_list(self.ref_columns)}"
        )
        if self.on_delete:
            sql += f" ON DELETE {self.on_delete}"
        if self.on_update:
            sql += f" ON UPDATE {self.on_update}"
        return sql


@dataclass(frozen=True)
class Index:
    """A (possibly unique) index over ``columns`` of ``table``."""

    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False

    def to_sql(self) -> str:
        unique = "UNIQUE " if self.unique else ""
        return f"CREATE {unique}INDEX {quote_ident(self.name)} ON {quote_ident(self.table)} {_column_list(self.columns)};"


@dataclass(frozen=True)
class Table:
    """A table: columns in declaration order, constraints sorted by name."""

    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", tuple(self.columns))
        object.__setattr__(self, "constraints", tuple(sorted(self.constraints, key=lambda c: c.name)))

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    def constraint(self, name: str) -> Constraint | None:
        return next((constraint for constraint in self.constraints if constraint.name == name), None)

    def to_sql(self, *, include_foreign_keys: bool = True) -> str:
        parts = [column.to_sql() for column in self.columns]
        parts += [
            constraint.to_sql()
            for constraint in self.constraints
            if include_foreign_keys or constraint.kind != FOREIGN_KEY
        ]
        return f"CREATE TABLE {quote_ident(self.name)} ({', '.join(parts)});"


@dataclass(frozen=True)
class Schema:
    """A validated set of tables and indexes, both sorted by name."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def __post_init__(self) -> None:
        _validate(self.tables, self.indexes)
        object.__setattr__(self, "tables", tuple(sorted(self.tables, key=lambda t: t.name)))
        object.__setattr__(self, "indexes", tuple(sorted(self.indexes, key=lambda i: i.name)))

    @property
    def table_names(self) -> tuple[str, ...]:
        return tuple(table.name for table in self.tables)

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)

    def index(self, name: str) -> Index | None:
        return next((index for index in self.indexes if index.name == name), None)


def _validate(tables: Iterable[Table], indexes: Iterable[Index]) -> None:
    by_name: dict[str, Table] = {}
    for table in tables:
        if table.name in by_name:
            raise SchemaValidationError("duplicate_table", f"table {table.name!r} is defined twice", table=table.name)
        by_name[table.name] = table
    indexes = list(indexes)

    for table in by_name.values():
        seen_columns: set[str] = set()
        for column in table.columns:
            if column.name in seen_columns:
                raise SchemaValidationError(
                    "duplicate_column",
                    f"column {column.name!r} is defined twice in table {table.name!r}",
                    table=table.name,
                    column=column.name,
                )
            seen_columns.add(column.name)
        seen_constraints: set[str] = set()
        for constraint in table.constraints:
            if constraint.name in seen_constraints:
                raise SchemaValidationError(
                    "duplicate_constraint",
                    f"constraint {constraint.name!r} is defined twice in table {table.name!r}",
                    table=table.name,
                )
            seen_constraints.add(constraint.name)
            _require_columns(table, constraint.columns, f"constraint {constraint.name!r}")
        if sum(constraint.kind == PRIMARY_KEY for constraint in table.constraints) > 1:
            raise SchemaValidationError(
                "multiple_primary_keys", f"table {table.name!r} has more than one primary key", table=table.name
            )

    seen_indexes: set[str] = set()
    for index in indexes:
        if index.name in seen_indexes:
            raise SchemaValidationError("duplicate_index", f"index {index.name!r} is defined twice", table=index.table)
        seen_indexes.add(index.name)
        table = by_name.get(index.table)
        if table is None:
            raise SchemaValidationError(
                "unknown_table", f"index {index.name!r} is on unknown table {index.table!r}", table=index.table
            )
        _require_columns(table, index.columns, f"index {index.name!r}")

    for table in by_name.values():
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                _validate_foreign_key(table, constraint, by_name, indexes)


def _require_columns(table: Table, columns: Iterable[str], owner: str) -> None:
    for column in columns:
        if table.column(column) is None:
            raise SchemaValidationError(
                "unknown_column",
                f"{owner} references unknown column {column!r} of table {table.name!r}",
                table=table.name,
                column=column,
            )


def _validate_foreign_key(
    table: Table, constraint: Constraint, tables: dict[str, Table], indexes: list[Index]
) -> None:
    def invalid(message: str) -> SchemaValidationError:
        return SchemaValidationError(
            "invalid_foreign_key", f"foreign key {constraint.name!r} on {table.name!r} {message}", table=table.name
        )

    target = tables.get(constraint.ref_table or "")
    if target is None:
        raise invalid(f"references unknown table {constraint.ref_table!r}")
    missing = [column for column in constraint.ref_columns if target.column(column) is None]
    if missing:
        raise invalid(f"references unknown column {missing[0]!r} of table {target.name!r}")
    if not constraint.ref_columns or len(constraint.ref_columns) != len(constraint.columns):
        raise invalid("has a different number of local and referenced columns")
    unique_keys = {frozenset(c.columns) for c in target.constraints if c.kind in (PRIMARY_KEY, UNIQUE)}
    unique_keys |= {frozenset(i.columns) for i in indexes if i.unique and i.table == target.name}
    if frozenset(constraint.ref_columns) not in unique_keys:
        raise invalid(f"targets columns of {target.name!r} that are not a primary key or unique key")


# --------------------------------------------------------------------------- parsing


class _Token(NamedTuple):
    kind: str
    text: str
    line: int

    def is_word(self, *words: str) -> bool:
        return self.kind == "word" and self.text.upper() in words


def _tokenize(sql: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(sql):
        match = _TOKEN_RE.match(sql, position)
        line = sql.count("\n", 0, position) + 1
        if match is None:
            raise DDLParseError(f"unexpected character {sql[position]!r} at line {line}")
        if match.lastgroup != "space":
            tokens.append(_Token(match.lastgroup or "", match.group(), line))
        position = match.end()
    return tokens


class _Cursor:
    def __init__(self, tokens: list[_Token]):
        self.tokens = tokens
        self.position = 0

    def peek(self) -> _Token | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def done(self) -> bool:
        return self.position >= len(self.tokens)

    def error(self, message: str) -> DDLParseError:
        token = self.peek() or (self.tokens[-1] if self.tokens else None)
        where = f" near {token.text!r} at line {token.line}" if token else ""
        return DDLParseError(message + where)

    def next(self) -> _Token:
        token = self.peek()
        if token is None:
            raise self.error("unexpected end of statement")
        self.position += 1
        return token

    def accept_keyword(self, *words: str) -> bool:
        tokens = self.tokens[self.position : self.position + len(words)]
        if len(tokens) == len(words) and all(t.is_word(w) for t, w in zip(tokens, words)):
            self.position += len(words)
            return True
        return False

    def expect_keyword(self, *words: str) -> None:
        if not self.accept_keyword(*words):
            raise self.error(f"expected {' '.join(words)}")

    def accept_punct(self, char: str) -> bool:
        token = self.peek()
        if token is not None and token.kind == "punct" and token.text == char:
            self.position += 1
            return True
        return False

    def expect_punct(self, char: str) -> None:
        if not self.accept_punct(char):
            raise self.error(f"expected {char!r}")

    def expect_done(self) -> None:
        if not self.done():
            raise self.error("unexpected token")

    def identifier(self) -> str:
        token = self.peek()
        if token is None or token.kind not in ("word", "qident"):
            raise self.error("expected an identifier")
        self.position += 1
        if token.kind == "word":
            return token.text.lower()
        if token.text.startswith('"'):
            return token.text[1:-1].replace('""', '"')
        return token.text[1:-1]

    def identifier_list(self) -> tuple[str, ...]:
        self.expect_punct("(")
        names = [self.identifier()]
        while self.accept_punct(","):
            names.append(self.identifier())
        self.expect_punct(")")
        return tuple(names)

    def balanced_until_close(self) -> list[_Token]:
        """Tokens up to the ``)`` matching an already consumed ``(``, which is consumed."""
        depth = 0
        collected: list[_Token] = []
        while True:
            token = self.next()
            if token.kind == "punct" and token.text == "(":
                depth += 1
            elif token.kind == "punct" and token.text == ")":
                if depth == 0:
                    return collected
                depth -= 1
            collected.append(token)

    def take_until_keyword(self, words: frozenset[str]) -> list[_Token]:
        depth = 0
        collected: list[_Token] = []
        while not self.done():
            token = self.tokens[self.position]
            if depth == 0 and token.kind == "word" and token.text.upper() in words:
                break
            if token.kind == "punct" and token.text == "(":
                depth += 1
            elif token.kind == "punct" and token.text == ")":
                depth -= 1
            collected.append(token)
            self.position += 1
        if depth != 0:
            raise self.error("unbalanced parentheses")
        return collected


def _render_expression(tokens: list[_Token], cursor: _Cursor) -> str:
    if not tokens:
        raise cursor.error("expected an expression")
    parts: list[str] = []
    previous: _Token | None = None
    for token in tokens:
        text = token.text.lower() if token.kind == "word" else token.text
        glued = previous is not None and (
            text in (")", ",", ".", "::")
            or previous.text in ("(", ".", "::")
            or (text == "(" and previous.kind == "word" and previous.text.upper() not in _SPACED_KEYWORDS)
        )
        parts.append(text if previous is None or glued else " " + text)
        previous = token
    return "".join(parts)


def _parse_type(cursor: _Cursor) -> str:
    words: list[str] = []
    suffix: list[str] = []
    params: list[str] = []
    while True:
        token = cursor.peek()
        if token is not None and token.kind == "word" and (
            token.text.upper() in _TYPE_CONTINUATION_WORDS
            if words
            else token.text.upper() not in _COLUMN_KEYWORDS
        ):
            (suffix if params else words).append(token.text.upper())
            cursor.position += 1
        elif token is not None and token.kind == "punct" and token.text == "(" and words and not params:
            cursor.position += 1
            params.append(cursor.next().text)
            while cursor.accept_punct(","):
                params.append(cursor.next().text)
            cursor.expect_punct(")")
            if not all(param.isdigit() for param in params):
                raise cursor.error("type parameters must be integers")
        else:
            break
    if not words:
        raise cursor.error("expected a column type")
    base = " ".join(words)
    rendered = _TYPE_ALIASES.get(base, base)
    if params:
        rendered += "(" + ",".join(str(int(param)) for param in params) + ")"
    if suffix:
        rendered += " " + " ".join(suffix)
    return rendered


def normalize_type(text: str) -> str:
    """Return the canonical form of an SQL type, e.g. ``int`` -> ``INTEGER``."""
    cursor = _Cursor(_tokenize(text))
    rendered = _parse_type(cursor)
    cursor.expect_done()
    return rendered


def _parse_action(cursor: _Cursor) -> str | None:
    for words in (("CASCADE",), ("RESTRICT",), ("SET", "NULL"), ("SET", "DEFAULT"), ("NO", "ACTION")):
        if cursor.accept_keyword(*words):
            return None if words == ("NO", "ACTION") else " ".join(words)
    raise cursor.error("expected a referential action")


def _parse_references(cursor: _Cursor, name: str | None, columns: tuple[str, ...]) -> Constraint:
    ref_table = cursor.identifier()
    ref_columns = cursor.identifier_list()
    actions: dict[str, str | None] = {"DELETE": None, "UPDATE": None}
    while cursor.accept_keyword("ON"):
        event = cursor.next().text.upper()
        if event not in actions:
            raise cursor.error("expected DELETE or UPDATE")
        actions[event] = _parse_action(cursor)
    return Constraint(
        name=name or "",
        kind=FOREIGN_KEY,
        columns=columns,
        ref_table=ref_table,
        ref_columns=ref_columns,
        on_delete=actions["DELETE"],
        on_update=actions["UPDATE"],
    )


def _parse_check(cursor: _Cursor, name: str | None) -> Constraint:
    cursor.expect_punct("(")
    expression = _render_expression(cursor.balanced_until_close(), cursor)
    return Constraint(name=name or "", kind=CHECK, expression=expression)


def _parse_column(cursor: _Cursor) -> tuple[Column, list[Constraint]]:
    name = cursor.identifier()
    data_type = _parse_type(cursor)
    nullable = True
    default: str | None = None
    constraints: list[Constraint] = []
    while not cursor.done():
        constraint_name = cursor.identifier() if cursor.accept_keyword("CONSTRAINT") else None
        if cursor.accept_keyword("NOT", "NULL"):
            nullable = False
        elif cursor.accept_keyword("NULL"):
            nullable = True
        elif cursor.accept_keyword("DEFAULT"):
            default = _render_expression(cursor.take_until_keyword(_COLUMN_KEYWORDS), cursor)
        elif cursor.accept_keyword("PRIMARY", "KEY"):
            nullable = False
            constraints.append(Constraint(name=constraint_name or "", kind=PRIMARY_KEY, columns=(name,)))
        elif cursor.accept_keyword("UNIQUE"):
            constraints.append(Constraint(name=constraint_name or "", kind=UNIQUE, columns=(name,)))
        elif cursor.accept_keyword("REFERENCES"):
            constraints.append(_parse_references(cursor, constraint_name, (name,)))
        elif cursor.accept_keyword("CHECK"):
            constraints.append(_parse_check(cursor, constraint_name))
        else:
            raise cursor.error(f"unsupported clause in definition of column {name!r}")
    return Column(name=name, data_type=data_type, nullable=nullable, default=default), constraints


def _parse_table_constraint(cursor: _Cursor) -> Constraint:
    name = cursor.identifier() if cursor.accept_keyword("CONSTRAINT") else None
    if cursor.accept_keyword("PRIMARY", "KEY"):
        constraint = Constraint(name=name or "", kind=PRIMARY_KEY, columns=cursor.identifier_list())
    elif cursor.accept_keyword("UNIQUE"):
        constraint = Constraint(name=name or "", kind=UNIQUE, columns=cursor.identifier_list())
    elif cursor.accept_keyword("FOREIGN", "KEY"):
        columns = cursor.identifier_list()
        cursor.expect_keyword("REFERENCES")
        constraint = _parse_references(cursor, name, columns)
    elif cursor.accept_keyword("CHECK"):
        constraint = _parse_check(cursor, name)
    else:
        raise cursor.error("expected PRIMARY KEY, UNIQUE, FOREIGN KEY or CHECK")
    cursor.expect_done()
    return constraint


def _default_constraint_name(table: str, constraint: Constraint) -> str:
    joined = "_".join(constraint.columns)
    if constraint.kind == PRIMARY_KEY:
        return f"{table}_pkey"
    if constraint.kind == UNIQUE:
        return f"{table}_{joined}_key"
    if constraint.kind == FOREIGN_KEY:
        return f"{table}_{joined}_fkey"
    return f"{table}_check"


def _name_constraints(table: str, constraints: list[Constraint]) -> list[Constraint]:
    used = {constraint.name for constraint in constraints if constraint.name}
    named: list[Constraint] = []
    for constraint in constraints:
        if not constraint.name:
            base = _default_constraint_name(table, constraint)
            candidate, counter = base, 0
            while candidate in used:
                counter += 1
                candidate = f"{base}{counter}"
            used.add(candidate)
            constraint = replace(constraint, name=candidate)
        named.append(constraint)
    return named


def _split_elements(cursor: _Cursor) -> list[list[_Token]]:
    cursor.expect_punct("(")
    elements: list[list[_Token]] = [[]]
    depth = 0
    for token in cursor.balanced_until_close():
        if token.kind == "punct" and token.text == "(":
            depth += 1
        elif token.kind == "punct" and token.text == ")":
            depth -= 1
        if depth == 0 and token.kind == "punct" and token.text == ",":
            elements.append([])
        else:
            elements[-1].append(token)
    if any(not element for element in elements):
        raise cursor.error("empty table element")
    return elements


def _parse_create_table(cursor: _Cursor) -> Table:
    cursor.accept_keyword("IF", "NOT", "EXISTS")
    name = cursor.identifier()
    columns: list[Column] = []
    constraints: list[Constraint] = []
    for element in _split_elements(cursor):
        element_cursor = _Cursor(element)
        if element[0].kind == "word" and element[0].text.upper() in _TABLE_CONSTRAINT_STARTS:
            constraints.append(_parse_table_constraint(element_cursor))
        else:
            column, column_constraints = _parse_column(element_cursor)
            columns.append(column)
            constraints.extend(column_constraints)
    cursor.expect_done()
    primary_columns = {c for constraint in constraints if constraint.kind == PRIMARY_KEY for c in constraint.columns}
    columns = [replace(column, nullable=False) if column.name in primary_columns else column for column in columns]
    return Table(name=name, columns=tuple(columns), constraints=tuple(_name_constraints(name, constraints)))


def _parse_create_index(cursor: _Cursor, unique: bool) -> Index:
    cursor.accept_keyword("IF", "NOT", "EXISTS")
    name = cursor.identifier()
    cursor.expect_keyword("ON")
    table = cursor.identifier()
    columns = cursor.identifier_list()
    cursor.expect_done()
    return Index(name=name, table=table, columns=columns, unique=unique)


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = [[]]
    for token in tokens:
        if token.kind == "punct" and token.text == ";":
            statements.append([])
        else:
            statements[-1].append(token)
    return [statement for statement in statements if statement]


def parse_schema(sql: str) -> Schema:
    """Parse DDL text into a validated :class:`Schema`.

    Raises :class:`DDLParseError` for malformed or unsupported DDL and
    :class:`SchemaValidationError` when the parsed schema is invalid.
    """
    if not isinstance(sql, str):
        raise TypeError(f"sql must be a string, got {type(sql).__name__}")
    tables: list[Table] = []
    indexes: list[Index] = []
    for statement in _split_statements(_tokenize(sql)):
        cursor = _Cursor(statement)
        cursor.expect_keyword("CREATE")
        if cursor.accept_keyword("TABLE"):
            tables.append(_parse_create_table(cursor))
        elif cursor.accept_keyword("UNIQUE", "INDEX"):
            indexes.append(_parse_create_index(cursor, unique=True))
        elif cursor.accept_keyword("INDEX"):
            indexes.append(_parse_create_index(cursor, unique=False))
        else:
            raise cursor.error("only CREATE TABLE and CREATE INDEX statements are supported")
    return Schema(tables=tuple(tables), indexes=tuple(indexes))
