"""Structured DDL parser and normalized SQL schema model.

Pure standard library.  :func:`parse_ddl` reads a deterministic subset of SQL
DDL and returns an immutable :class:`Schema`:

- ``CREATE TABLE [IF NOT EXISTS] name (...)`` with column definitions
  (``NOT NULL``, ``NULL``, ``DEFAULT``, ``PRIMARY KEY``, ``UNIQUE``,
  ``REFERENCES``, ``CHECK``) and table constraints (``PRIMARY KEY``,
  ``UNIQUE``, ``FOREIGN KEY``, ``CHECK``), optionally named with
  ``CONSTRAINT name``;
- ``CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table (columns)``.

Normalization makes equivalent definitions compare equal: unquoted
identifiers are lower-cased, types and expressions are upper-cased with
canonical spacing and common aliases (``INT`` -> ``INTEGER``, ``BOOL`` ->
``BOOLEAN``, ...), column-level constraints become named table constraints
(PostgreSQL naming: ``<table>_pkey``, ``<table>_<cols>_key``,
``<table>_<cols>_fkey``) and primary-key columns are ``NOT NULL``.

Anything outside the subset, and any inconsistent schema (duplicate tables,
columns, indexes or constraints, unknown columns, dangling foreign keys),
raises :class:`SchemaValidationError` so callers fail closed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import NoReturn

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"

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
}

# Words that end a column type or a DEFAULT expression.
_COLUMN_MODIFIERS = frozenset(
    {"CONSTRAINT", "NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK"}
)
_TABLE_CONSTRAINT_STARTS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"})
_FK_ACTIONS = (("CASCADE",), ("RESTRICT",), ("NO", "ACTION"), ("SET", "NULL"), ("SET", "DEFAULT"))
_RESERVED_IDENTIFIERS = frozenset(
    {
        "check", "column", "constraint", "default", "from", "group", "index", "key",
        "order", "primary", "references", "select", "table", "unique", "user", "where",
    }
)
_PLAIN_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_$]*")

_TOKEN_RE = re.compile(
    r"""
    (?P<skip>\s+|--[^\n]*|/\*.*?\*/)
    |(?P<string>'(?:[^']|'')*')
    |(?P<qident>"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\])
    |(?P<number>\d+(?:\.\d+)?)
    |(?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    |(?P<symbol>::|<>|<=|>=|!=|\|\||[(),;.=<>+\-*/%])
    """,
    re.DOTALL | re.VERBOSE,
)


class SchemaValidationError(ValueError):
    """Raised when DDL cannot be parsed or describes an inconsistent schema.

    ``code`` is a stable machine-readable reason such as ``duplicate_table``,
    ``duplicate_column`` or ``invalid_foreign_key``.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def quote_identifier(name: str) -> str:
    """Render a normalized (possibly dotted) identifier as SQL."""
    parts = []
    for part in name.split("."):
        if _PLAIN_IDENTIFIER.fullmatch(part) and part not in _RESERVED_IDENTIFIERS:
            parts.append(part)
        else:
            parts.append('"' + part.replace('"', '""') + '"')
    return ".".join(parts)


def _column_list_sql(columns: tuple[str, ...]) -> str:
    return "(" + ", ".join(quote_identifier(column) for column in columns) + ")"


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None

    def to_sql(self) -> str:
        sql = f"{quote_identifier(self.name)} {self.data_type}"
        if not self.nullable:
            sql += " NOT NULL"
        if self.default is not None:
            sql += f" DEFAULT {self.default}"
        return sql


@dataclass(frozen=True)
class Constraint:
    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()
    expression: str | None = None

    def to_sql(self) -> str:
        prefix = f"CONSTRAINT {quote_identifier(self.name)} "
        if self.kind == PRIMARY_KEY:
            return prefix + "PRIMARY KEY " + _column_list_sql(self.columns)
        if self.kind == UNIQUE:
            return prefix + "UNIQUE " + _column_list_sql(self.columns)
        if self.kind == FOREIGN_KEY:
            sql = (
                f"{prefix}FOREIGN KEY {_column_list_sql(self.columns)} "
                f"REFERENCES {quote_identifier(self.ref_table or '')} {_column_list_sql(self.ref_columns)}"
            )
            return " ".join((sql, *self.actions))
        return prefix + f"CHECK ({self.expression})"


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False

    def to_sql(self) -> str:
        unique = "UNIQUE " if self.unique else ""
        return (
            f"CREATE {unique}INDEX {quote_identifier(self.name)} "
            f"ON {quote_identifier(self.table)} {_column_list_sql(self.columns)};"
        )


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    def to_sql(self) -> str:
        items = [column.to_sql() for column in self.columns]
        items.extend(constraint.to_sql() for constraint in self.constraints)
        return f"CREATE TABLE {quote_identifier(self.name)} ({', '.join(items)});"


@dataclass(frozen=True)
class Schema:
    """Validated schema; tables and indexes are sorted by name."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)

    def index(self, name: str) -> Index | None:
        return next((index for index in self.indexes if index.name == name), None)


def build_schema(tables: list[Table] | tuple[Table, ...], indexes: list[Index] | tuple[Index, ...] = ()) -> Schema:
    """Validate tables and indexes and return a normalized :class:`Schema`."""
    by_name: dict[str, Table] = {}
    for table in tables:
        if table.name in by_name:
            raise SchemaValidationError("duplicate_table", f"table {table.name!r} is defined more than once")
        by_name[table.name] = table

    constraint_names: set[str] = set()
    for table in tables:
        _validate_table(table, constraint_names)
    for table in tables:
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                _validate_foreign_key(table, constraint, by_name)

    index_names: set[str] = set()
    for index in indexes:
        if index.name in index_names:
            raise SchemaValidationError("duplicate_index", f"index {index.name!r} is defined more than once")
        index_names.add(index.name)
        table = by_name.get(index.table)
        if table is None:
            raise SchemaValidationError("unknown_table", f"index {index.name!r} targets unknown table {index.table!r}")
        _require_columns(table, index.columns, f"index {index.name!r}")

    return Schema(
        tables=tuple(sorted(tables, key=lambda table: table.name)),
        indexes=tuple(sorted(indexes, key=lambda index: index.name)),
    )


def _validate_table(table: Table, constraint_names: set[str]) -> None:
    seen: set[str] = set()
    for column in table.columns:
        if column.name in seen:
            raise SchemaValidationError(
                "duplicate_column", f"column {column.name!r} is defined more than once in table {table.name!r}"
            )
        seen.add(column.name)
    if sum(constraint.kind == PRIMARY_KEY for constraint in table.constraints) > 1:
        raise SchemaValidationError("multiple_primary_keys", f"table {table.name!r} has more than one primary key")
    for constraint in table.constraints:
        if constraint.name in constraint_names:
            raise SchemaValidationError(
                "duplicate_constraint", f"constraint {constraint.name!r} is defined more than once"
            )
        constraint_names.add(constraint.name)
        _require_columns(table, constraint.columns, f"constraint {constraint.name!r}")


def _validate_foreign_key(table: Table, constraint: Constraint, tables: dict[str, Table]) -> None:
    label = f"foreign key {constraint.name!r} on table {table.name!r}"
    target = tables.get(constraint.ref_table or "")
    if target is None:
        raise SchemaValidationError("invalid_foreign_key", f"{label} references unknown table {constraint.ref_table!r}")
    if len(constraint.columns) != len(constraint.ref_columns):
        raise SchemaValidationError("invalid_foreign_key", f"{label} has mismatched column counts")
    for column in constraint.ref_columns:
        if target.column(column) is None:
            raise SchemaValidationError(
                "invalid_foreign_key", f"{label} references unknown column {target.name}.{column}"
            )


def _require_columns(table: Table, columns: tuple[str, ...], label: str) -> None:
    for column in columns:
        if table.column(column) is None:
            raise SchemaValidationError("unknown_column", f"{label} uses unknown column {table.name}.{column}")


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str

    @property
    def upper(self) -> str:
        return self.text.upper() if self.kind == "word" else ""


def _tokenize(sql: str) -> list[_Token]:
    tokens = []
    position = 0
    while position < len(sql):
        match = _TOKEN_RE.match(sql, position)
        if match is None:
            raise SchemaValidationError("syntax_error", f"unexpected character {sql[position]!r} at offset {position}")
        position = match.end()
        if match.lastgroup != "skip":
            tokens.append(_Token(match.lastgroup or "", match.group()))
    return tokens


def _render(tokens: list[_Token]) -> str:
    """Render expression tokens with canonical case and spacing."""
    out = ""
    previous: _Token | None = None
    for token in tokens:
        text = token.upper or token.text
        glue = (
            previous is None
            or previous.text in ("(", ".", "::")
            or text in (")", ",", ".", "::")
            or (text == "(" and previous.kind == "word")
        )
        out += text if glue else " " + text
        previous = token
    return out


class _StatementParser:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.position = 0

    def peek(self) -> _Token | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def at_words(self, *words: str) -> bool:
        window = self.tokens[self.position : self.position + len(words)]
        return len(window) == len(words) and all(token.upper == word for token, word in zip(window, words))

    def accept(self, *words: str) -> bool:
        if self.at_words(*words):
            self.position += len(words)
            return True
        return False

    def expect(self, *words: str) -> None:
        if not self.accept(*words):
            self.fail(f"expected {' '.join(words)}")

    def at_symbol(self, symbol: str) -> bool:
        token = self.peek()
        return token is not None and token.kind == "symbol" and token.text == symbol

    def accept_symbol(self, symbol: str) -> bool:
        if self.at_symbol(symbol):
            self.position += 1
            return True
        return False

    def expect_symbol(self, symbol: str) -> None:
        if not self.accept_symbol(symbol):
            self.fail(f"expected {symbol!r}")

    def fail(self, message: str) -> NoReturn:
        token = self.peek()
        found = token.text if token else "end of statement"
        raise SchemaValidationError("syntax_error", f"{message}, found {found!r}")

    def identifier(self) -> str:
        parts = [self._identifier_part()]
        while self.accept_symbol("."):
            parts.append(self._identifier_part())
        return ".".join(parts)

    def _identifier_part(self) -> str:
        token = self.peek()
        if token is None or token.kind not in ("word", "qident"):
            self.fail("expected identifier")
        self.position += 1
        if token.kind == "word":
            return token.text.lower()
        if token.text.startswith('"'):
            return token.text[1:-1].replace('""', '"')
        return token.text[1:-1]

    def identifier_list(self) -> tuple[str, ...]:
        self.expect_symbol("(")
        names = [self.identifier()]
        while self.accept_symbol(","):
            names.append(self.identifier())
        self.expect_symbol(")")
        return tuple(names)

    def group(self) -> list[_Token]:
        """Consume a balanced parenthesized group and return its inner tokens."""
        self.expect_symbol("(")
        start = self.position
        depth = 1
        while depth:
            token = self.peek()
            if token is None:
                self.fail("unbalanced parentheses")
            if token.kind == "symbol" and token.text in "()":
                depth += 1 if token.text == "(" else -1
            self.position += 1
        return self.tokens[start : self.position - 1]

    def parse(self) -> Table | Index:
        if self.accept("CREATE", "TABLE"):
            result: Table | Index = self.parse_table()
        elif self.accept("CREATE", "INDEX") or self.accept("CREATE", "UNIQUE", "INDEX"):
            result = self.parse_index(unique=self.tokens[1].upper == "UNIQUE")
        else:
            raise SchemaValidationError("unsupported_statement", f"unsupported statement: {_render(self.tokens)}")
        if self.peek() is not None:
            self.fail("unexpected trailing tokens")
        return result

    def parse_index(self, unique: bool) -> Index:
        self.accept("IF", "NOT", "EXISTS")
        name = self.identifier()
        self.expect("ON")
        table = self.identifier()
        return Index(name=name, table=table, columns=self.identifier_list(), unique=unique)

    def parse_table(self) -> Table:
        self.accept("IF", "NOT", "EXISTS")
        name = self.identifier()
        columns: list[Column] = []
        constraints: list[Constraint] = []
        self.expect_symbol("(")
        while True:
            token = self.peek()
            if token is not None and token.upper in _TABLE_CONSTRAINT_STARTS:
                constraints.append(self.table_constraint(name, len(constraints)))
            else:
                column, column_constraints = self.column_definition(name, len(constraints))
                columns.append(column)
                constraints.extend(column_constraints)
            if not self.accept_symbol(","):
                break
        self.expect_symbol(")")
        primary_columns = {
            column for constraint in constraints if constraint.kind == PRIMARY_KEY for column in constraint.columns
        }
        columns = [replace(column, nullable=False) if column.name in primary_columns else column for column in columns]
        return Table(name=name, columns=tuple(columns), constraints=tuple(constraints))

    def table_constraint(self, table: str, position: int) -> Constraint:
        name = self.identifier() if self.accept("CONSTRAINT") else None
        if self.accept("PRIMARY", "KEY"):
            constraint = Constraint(name="", kind=PRIMARY_KEY, columns=self.identifier_list())
        elif self.accept("UNIQUE"):
            constraint = Constraint(name="", kind=UNIQUE, columns=self.identifier_list())
        elif self.accept("FOREIGN", "KEY"):
            constraint = self.references(self.identifier_list())
        elif self.accept("CHECK"):
            constraint = Constraint(name="", kind=CHECK, expression=_render(self.group()))
        else:
            self.fail("expected table constraint")
        return replace(constraint, name=name or _default_constraint_name(table, constraint, position))

    def references(self, columns: tuple[str, ...]) -> Constraint:
        self.expect("REFERENCES")
        ref_table = self.identifier()
        if not self.at_symbol("("):
            self.fail("foreign keys must list referenced columns")
        ref_columns = self.identifier_list()
        actions = []
        while self.accept("ON"):
            event = "DELETE" if self.accept("DELETE") else "UPDATE" if self.accept("UPDATE") else None
            if event is None:
                self.fail("expected DELETE or UPDATE")
            action = next((words for words in _FK_ACTIONS if self.accept(*words)), None)
            if action is None:
                self.fail("expected referential action")
            actions.append(f"ON {event} {' '.join(action)}")
        return Constraint(
            name="",
            kind=FOREIGN_KEY,
            columns=columns,
            ref_table=ref_table,
            ref_columns=ref_columns,
            actions=tuple(actions),
        )

    def column_definition(self, table: str, position: int) -> tuple[Column, list[Constraint]]:
        name = self.identifier()
        data_type = self.column_type()
        nullable = True
        default = None
        constraints: list[Constraint] = []
        while True:
            constraint_name = self.identifier() if self.accept("CONSTRAINT") else None
            constraint = None
            if self.accept("NOT", "NULL"):
                nullable = False
            elif self.accept("NULL"):
                nullable = True
            elif self.accept("DEFAULT"):
                default = self.default_expression()
            elif self.accept("PRIMARY", "KEY"):
                constraint = Constraint(name="", kind=PRIMARY_KEY, columns=(name,))
            elif self.accept("UNIQUE"):
                constraint = Constraint(name="", kind=UNIQUE, columns=(name,))
            elif self.at_words("REFERENCES"):
                constraint = self.references((name,))
            elif self.accept("CHECK"):
                constraint = Constraint(name="", kind=CHECK, columns=(name,), expression=_render(self.group()))
            elif constraint_name is None and (self.peek() is None or self.at_symbol(",") or self.at_symbol(")")):
                break
            else:
                self.fail(f"unexpected token in definition of column {name!r}")
            if constraint is not None:
                default_name = _default_constraint_name(table, constraint, position + len(constraints))
                constraints.append(replace(constraint, name=constraint_name or default_name))
            elif constraint_name is not None:
                self.fail("CONSTRAINT name must precede a constraint")
        return Column(name=name, data_type=data_type, nullable=nullable, default=default), constraints

    def column_type(self) -> str:
        words: list[str] = []
        arguments = ""
        suffix: list[str] = []
        while True:
            token = self.peek()
            if token is None or token.kind == "symbol" and token.text != "(" or token.upper in _COLUMN_MODIFIERS:
                break
            if token.kind == "symbol":
                if not words or arguments:
                    self.fail("unexpected type arguments")
                arguments = "(" + _render(self.group()) + ")"
            elif token.kind == "word":
                (suffix if arguments else words).append(token.upper)
                self.position += 1
            else:
                self.fail("expected column type")
        if not words:
            self.fail("expected column type")
        base = " ".join(words)
        return " ".join((_TYPE_ALIASES.get(base, base) + arguments, *suffix))

    def default_expression(self) -> str:
        tokens: list[_Token] = []
        while True:
            token = self.peek()
            if token is None or (tokens and token.upper in _COLUMN_MODIFIERS):
                break
            if token.kind == "symbol" and token.text in (",", ")"):
                break
            if token.kind == "symbol" and token.text == "(":
                tokens.append(token)
                tokens.extend(self.group())
                tokens.append(_Token("symbol", ")"))
            else:
                tokens.append(token)
                self.position += 1
        if not tokens:
            self.fail("expected DEFAULT expression")
        return _render(tokens)


def _default_constraint_name(table: str, constraint: Constraint, position: int) -> str:
    prefix = table.replace(".", "_")
    columns = "_".join(constraint.columns)
    if constraint.kind == PRIMARY_KEY:
        return f"{prefix}_pkey"
    if constraint.kind == UNIQUE:
        return f"{prefix}_{columns}_key"
    if constraint.kind == FOREIGN_KEY:
        return f"{prefix}_{columns}_fkey"
    return f"{prefix}_{columns}_check" if columns else f"{prefix}_check{position + 1}"


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = [[]]
    for token in tokens:
        if token.kind == "symbol" and token.text == ";":
            statements.append([])
        else:
            statements[-1].append(token)
    return [statement for statement in statements if statement]


def parse_ddl(sql: str) -> Schema:
    """Parse DDL text into a validated, normalized :class:`Schema`."""
    tables: list[Table] = []
    indexes: list[Index] = []
    for statement in _split_statements(_tokenize(sql)):
        parsed = _StatementParser(statement).parse()
        if isinstance(parsed, Table):
            tables.append(parsed)
        else:
            indexes.append(parsed)
    return build_schema(tables, indexes)
