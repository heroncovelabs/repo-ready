"""Parse SQL DDL into a normalized, validated schema model.

:func:`parse_schema` reads a string of ``;``-separated statements, each one
of:

- ``CREATE TABLE [IF NOT EXISTS] name (...)`` with column definitions
  (``name TYPE [(args)]`` followed by ``NOT NULL``, ``NULL``,
  ``DEFAULT expr``, ``PRIMARY KEY``, ``UNIQUE``, ``CHECK (expr)`` or
  ``REFERENCES table [(columns)] [ON DELETE|UPDATE action]``, each optionally
  named with ``CONSTRAINT name``) and table constraints (``PRIMARY KEY``,
  ``UNIQUE``, ``FOREIGN KEY ... REFERENCES ...`` and ``CHECK``);
- ``CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table (columns)``.

The result is normalized: unquoted identifiers are lower-cased, type names
are upper-cased with common aliases folded (``INT`` -> ``INTEGER``,
``CHARACTER VARYING`` -> ``VARCHAR``, ...), every constraint is lifted to the
table level and given a deterministic name when unnamed, primary-key columns
are ``NOT NULL``, and tables, indexes and constraints are sorted by name.

:func:`build_schema` validates hand-built models the same way. Anything
unsupported or inconsistent fails closed with :class:`SchemaValidationError`,
whose ``code`` is one of :data:`ERROR_CODES`. Only the Python standard
library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

__all__ = [
    "CHECK",
    "CONSTRAINT_KINDS",
    "ERROR_CODES",
    "FOREIGN_KEY",
    "PRIMARY_KEY",
    "UNIQUE",
    "Column",
    "Constraint",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "build_schema",
    "parse_schema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"

CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY, CHECK)

ERROR_CODES = (
    "parse_error",
    "duplicate_table",
    "duplicate_column",
    "duplicate_index",
    "duplicate_constraint",
    "unknown_table",
    "unknown_column",
    "invalid_constraint",
    "invalid_foreign_key",
)

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT2": "SMALLINT",
    "INT4": "INTEGER",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "CHARACTER": "CHAR",
    "CHARACTER VARYING": "VARCHAR",
    "DECIMAL": "NUMERIC",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
}

# Words that end a column type and start a column constraint.
_COLUMN_KEYWORDS = frozenset({"CONSTRAINT", "NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "CHECK", "REFERENCES"})

# Words that may follow the first word of a multi-word type such as DOUBLE PRECISION.
_TYPE_CONTINUATIONS = frozenset({"PRECISION", "VARYING", "WITH", "WITHOUT", "TIME", "ZONE"})

_FK_ACTIONS = (("CASCADE",), ("RESTRICT",), ("NO", "ACTION"), ("SET", "NULL"), ("SET", "DEFAULT"))

_CONSTRAINT_SUFFIXES = {UNIQUE: "key", FOREIGN_KEY: "fkey", CHECK: "check"}

_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    |(?P<string>'(?:[^']|'')*')
    |(?P<quoted>"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\])
    |(?P<number>\d+(?:\.\d+)?)
    |(?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    |(?P<symbol>.)
    """,
    re.VERBOSE | re.DOTALL,
)


class SchemaValidationError(ValueError):
    """Raised when DDL cannot be parsed or describes an inconsistent schema."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Column:
    """A column; ``type`` is normalized, e.g. ``"VARCHAR(255)"``."""

    name: str
    type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class Constraint:
    """A table constraint; ``kind`` is one of :data:`CONSTRAINT_KINDS`.

    Foreign keys set ``ref_table`` and ``ref_columns`` and optionally
    ``on_delete``/``on_update``; checks set ``expression``.
    """

    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False


@dataclass(frozen=True)
class Table:
    """A table; ``columns`` keep declaration order, ``constraints`` are sorted by name."""

    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)


@dataclass(frozen=True)
class Schema:
    """A validated schema; ``tables`` and ``indexes`` are sorted by name."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    start: int
    end: int

    @property
    def upper(self) -> str:
        return self.value.upper() if self.kind == "word" else ""


def _tokenize(source: str) -> list[_Token]:
    tokens = []
    for match in _TOKEN_RE.finditer(source):
        kind = match.lastgroup
        if kind == "space":
            continue
        value = match.group()
        if kind == "quoted":
            value = value[1:-1].replace('""', '"')
        tokens.append(_Token(kind, value, match.start(), match.end()))
    return tokens


class _Parser:
    def __init__(self, source: str) -> None:
        self.source = source
        self.tokens = _tokenize(source)
        self.pos = 0

    # -- token helpers -------------------------------------------------

    def done(self) -> bool:
        return self.pos >= len(self.tokens)

    def peek(self, offset: int = 0) -> _Token | None:
        index = self.pos + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def advance(self) -> _Token:
        token = self.peek()
        if token is None:
            raise self.error("unexpected end of input")
        self.pos += 1
        return token

    def at_keyword(self, *words: str) -> bool:
        return all((token := self.peek(offset)) is not None and token.upper == word for offset, word in enumerate(words))

    def accept_keyword(self, *words: str) -> bool:
        if self.at_keyword(*words):
            self.pos += len(words)
            return True
        return False

    def expect_keyword(self, *words: str) -> None:
        if not self.accept_keyword(*words):
            raise self.error(f"expected {' '.join(words)}")

    def at_symbol(self, symbol: str) -> bool:
        token = self.peek()
        return token is not None and token.kind == "symbol" and token.value == symbol

    def accept_symbol(self, symbol: str) -> bool:
        if self.at_symbol(symbol):
            self.pos += 1
            return True
        return False

    def expect_symbol(self, symbol: str) -> None:
        if not self.accept_symbol(symbol):
            raise self.error(f"expected {symbol!r}")

    def error(self, message: str) -> SchemaValidationError:
        token = self.peek()
        if token is None:
            return SchemaValidationError("parse_error", f"{message} at end of input")
        line = self.source.count("\n", 0, token.start) + 1
        return SchemaValidationError("parse_error", f"{message} at line {line} near {token.value!r}")

    def identifier(self) -> str:
        token = self.peek()
        if token is None or token.kind not in ("word", "quoted"):
            raise self.error("expected an identifier")
        self.pos += 1
        return token.value.lower() if token.kind == "word" else token.value

    def identifier_list(self) -> tuple[str, ...]:
        self.expect_symbol("(")
        names = [self.identifier()]
        while self.accept_symbol(","):
            names.append(self.identifier())
        self.expect_symbol(")")
        return tuple(names)

    def skip_group(self) -> tuple[int, int]:
        """Consume a balanced ``( ... )`` group and return its inner token range."""
        self.expect_symbol("(")
        first, depth = self.pos, 1
        while depth:
            token = self.advance()
            if token.kind == "symbol" and token.value in "()":
                depth += 1 if token.value == "(" else -1
        return first, self.pos - 1

    def text(self, first: int, last: int) -> str:
        """Return the source of tokens ``first`` to ``last`` (exclusive), whitespace-collapsed."""
        if first >= last:
            raise self.error("expected an expression")
        return " ".join(self.source[self.tokens[first].start : self.tokens[last - 1].end].split())

    def parenthesized_text(self) -> str:
        return self.text(*self.skip_group())

    # -- statements ----------------------------------------------------

    def statements(self) -> tuple[list[Table], list[Index]]:
        tables: list[Table] = []
        indexes: list[Index] = []
        while not self.done():
            if self.accept_symbol(";"):
                continue
            self.expect_keyword("CREATE")
            if self.accept_keyword("TABLE"):
                tables.append(self.create_table())
            elif self.at_keyword("UNIQUE") or self.at_keyword("INDEX"):
                indexes.append(self.create_index())
            else:
                raise self.error("expected TABLE or INDEX after CREATE")
            if not self.done():
                self.expect_symbol(";")
        return tables, indexes

    def create_table(self) -> Table:
        self.accept_keyword("IF", "NOT", "EXISTS")
        name = self.identifier()
        self.expect_symbol("(")
        columns: list[Column] = []
        constraints: list[Constraint] = []
        while True:
            if self.at_table_constraint():
                constraints.append(self.table_constraint())
            else:
                column, inline = self.column()
                columns.append(column)
                constraints.extend(inline)
            if self.accept_symbol(")"):
                break
            self.expect_symbol(",")
        return _assemble_table(name, columns, constraints)

    def create_index(self) -> Index:
        unique = self.accept_keyword("UNIQUE")
        self.expect_keyword("INDEX")
        self.accept_keyword("IF", "NOT", "EXISTS")
        name = self.identifier()
        self.expect_keyword("ON")
        table = self.identifier()
        return Index(name, table, self.identifier_list(), unique)

    # -- table elements ------------------------------------------------

    def at_table_constraint(self) -> bool:
        return (
            self.at_keyword("CONSTRAINT")
            or self.at_keyword("PRIMARY", "KEY")
            or self.at_keyword("FOREIGN", "KEY")
            or self.at_keyword("CHECK")
            or (self.at_keyword("UNIQUE") and (token := self.peek(1)) is not None and token.value == "(")
        )

    def table_constraint(self) -> Constraint:
        name = self.identifier() if self.accept_keyword("CONSTRAINT") else ""
        if self.accept_keyword("PRIMARY", "KEY"):
            return Constraint(name, PRIMARY_KEY, self.identifier_list())
        if self.accept_keyword("UNIQUE"):
            return Constraint(name, UNIQUE, self.identifier_list())
        if self.accept_keyword("FOREIGN", "KEY"):
            columns = self.identifier_list()
            self.expect_keyword("REFERENCES")
            return self.references(name, columns)
        if self.accept_keyword("CHECK"):
            return Constraint(name, CHECK, expression=self.parenthesized_text())
        raise self.error("expected PRIMARY KEY, UNIQUE, FOREIGN KEY or CHECK")

    def column(self) -> tuple[Column, list[Constraint]]:
        name = self.identifier()
        column_type = self.column_type()
        nullable, default = True, None
        constraints: list[Constraint] = []
        while not (self.done() or self.at_symbol(",") or self.at_symbol(")")):
            constraint_name = self.identifier() if self.accept_keyword("CONSTRAINT") else ""
            if self.accept_keyword("NOT", "NULL"):
                nullable = False
            elif self.accept_keyword("NULL"):
                nullable = True
            elif self.accept_keyword("DEFAULT"):
                default = self.default_expression()
            elif self.accept_keyword("PRIMARY", "KEY"):
                constraints.append(Constraint(constraint_name, PRIMARY_KEY, (name,)))
            elif self.accept_keyword("UNIQUE"):
                constraints.append(Constraint(constraint_name, UNIQUE, (name,)))
            elif self.accept_keyword("CHECK"):
                constraints.append(Constraint(constraint_name, CHECK, (name,), expression=self.parenthesized_text()))
            elif self.accept_keyword("REFERENCES"):
                constraints.append(self.references(constraint_name, (name,)))
            else:
                raise self.error(f"unsupported column constraint on {name!r}")
        return Column(name, column_type, nullable, default), constraints

    def column_type(self) -> str:
        token = self.peek()
        if token is None or token.kind != "word" or token.upper in _COLUMN_KEYWORDS:
            raise self.error("expected a column type")
        words = [token.upper]
        self.pos += 1
        while (token := self.peek()) is not None and token.upper in _TYPE_CONTINUATIONS:
            words.append(token.upper)
            self.pos += 1
        base = " ".join(words)
        base = _TYPE_ALIASES.get(base, base)
        if not self.at_symbol("("):
            return base
        self.expect_symbol("(")
        args = []
        while True:
            token = self.advance()
            if token.kind not in ("number", "word"):
                raise self.error(f"invalid arguments for type {base}")
            args.append(token.value.upper())
            if self.accept_symbol(")"):
                return f"{base}({','.join(args)})"
            self.expect_symbol(",")

    def default_expression(self) -> str | None:
        first = self.pos
        if self.accept_symbol("-") or self.accept_symbol("+"):
            if self.advance().kind != "number":
                raise self.error("expected a number")
        elif self.at_symbol("("):
            self.skip_group()
        else:
            token = self.advance()
            if token.kind not in ("word", "string", "number"):
                raise self.error("expected a default value")
            if token.kind == "word" and self.at_symbol("("):
                self.skip_group()
        text = self.text(first, self.pos)
        return None if text.upper() == "NULL" else text

    def references(self, name: str, columns: tuple[str, ...]) -> Constraint:
        ref_table = self.identifier()
        ref_columns = self.identifier_list() if self.at_symbol("(") else ()
        actions: dict[str, str | None] = {"DELETE": None, "UPDATE": None}
        while self.accept_keyword("ON"):
            event = self.advance().upper
            if event not in actions:
                raise self.error("expected DELETE or UPDATE after ON")
            actions[event] = self.fk_action()
        return Constraint(
            name,
            FOREIGN_KEY,
            columns,
            ref_table,
            ref_columns,
            on_delete=actions["DELETE"],
            on_update=actions["UPDATE"],
        )

    def fk_action(self) -> str | None:
        for words in _FK_ACTIONS:
            if self.accept_keyword(*words):
                # NO ACTION is the SQL default, so it normalizes to "unspecified".
                return None if words == ("NO", "ACTION") else " ".join(words)
        raise self.error("expected a foreign key action")


def _default_constraint_name(table: str, constraint: Constraint) -> str:
    if constraint.kind == PRIMARY_KEY:
        return f"{table}_pkey"
    return "_".join((table, *constraint.columns, _CONSTRAINT_SUFFIXES[constraint.kind]))


def _assemble_table(name: str, columns: list[Column], constraints: list[Constraint]) -> Table:
    """Name unnamed constraints and mark primary-key columns ``NOT NULL``."""
    named: list[Constraint] = []
    taken: set[str] = set()
    for constraint in constraints:
        if constraint.name:
            if constraint.name in taken:
                raise SchemaValidationError(
                    "duplicate_constraint", f"constraint {constraint.name!r} is defined more than once on {name!r}"
                )
            taken.add(constraint.name)
    for constraint in constraints:
        if not constraint.name:
            base = candidate = _default_constraint_name(name, constraint)
            suffix = 1
            while candidate in taken:
                candidate = f"{base}{suffix}"
                suffix += 1
            taken.add(candidate)
            constraint = replace(constraint, name=candidate)
        named.append(constraint)
    key_columns = {column for constraint in named if constraint.kind == PRIMARY_KEY for column in constraint.columns}
    columns = [replace(column, nullable=False) if column.name in key_columns else column for column in columns]
    return Table(name, tuple(columns), tuple(named))


def _validate_table(table: Table) -> None:
    seen: set[str] = set()
    for column in table.columns:
        if column.name in seen:
            raise SchemaValidationError(
                "duplicate_column", f"column {column.name!r} is defined more than once in {table.name!r}"
            )
        seen.add(column.name)
    names: set[str] = set()
    primary_keys = 0
    for constraint in table.constraints:
        if constraint.name in names:
            raise SchemaValidationError(
                "duplicate_constraint", f"constraint {constraint.name!r} is defined more than once on {table.name!r}"
            )
        names.add(constraint.name)
        if constraint.kind not in CONSTRAINT_KINDS:
            raise SchemaValidationError("invalid_constraint", f"unknown constraint kind {constraint.kind!r}")
        if constraint.kind != CHECK and not constraint.columns:
            raise SchemaValidationError("invalid_constraint", f"constraint {constraint.name!r} lists no columns")
        primary_keys += constraint.kind == PRIMARY_KEY
        for column in constraint.columns:
            if column not in seen:
                raise SchemaValidationError(
                    "unknown_column",
                    f"constraint {constraint.name!r} uses unknown column {column!r} of {table.name!r}",
                )
    if primary_keys > 1:
        raise SchemaValidationError("invalid_constraint", f"table {table.name!r} has more than one primary key")


def _resolve_foreign_key(
    table: Table, constraint: Constraint, tables: dict[str, Table], indexes: Iterable[Index]
) -> Constraint:
    """Check a foreign key's target and fill in implicit primary-key columns."""

    def invalid(reason: str) -> SchemaValidationError:
        return SchemaValidationError(
            "invalid_foreign_key", f"foreign key {constraint.name!r} on {table.name!r} {reason}"
        )

    target = tables.get(constraint.ref_table or "")
    if target is None:
        raise invalid(f"references unknown table {constraint.ref_table!r}")
    keys = {frozenset(c.columns): c.columns for c in target.constraints if c.kind in (PRIMARY_KEY, UNIQUE)}
    ref_columns = constraint.ref_columns
    if not ref_columns:
        primary = next((c.columns for c in target.constraints if c.kind == PRIMARY_KEY), ())
        if not primary:
            raise invalid(f"omits target columns but {target.name!r} has no primary key")
        ref_columns = primary
    if len(ref_columns) != len(constraint.columns):
        raise invalid("has a different number of local and referenced columns")
    for column in ref_columns:
        if target.column(column) is None:
            raise invalid(f"references unknown column {column!r} of {target.name!r}")
    keys.update({frozenset(index.columns): index.columns for index in indexes if index.unique and index.table == target.name})
    if frozenset(ref_columns) not in keys:
        raise invalid(f"references columns of {target.name!r} that are not a primary key or unique")
    return replace(constraint, ref_columns=ref_columns)


def build_schema(tables: Iterable[Table], indexes: Iterable[Index] = ()) -> Schema:
    """Validate tables and indexes and return them as a normalized :class:`Schema`."""
    by_name: dict[str, Table] = {}
    for table in tables:
        if table.name in by_name:
            raise SchemaValidationError("duplicate_table", f"table {table.name!r} is defined more than once")
        _validate_table(table)
        by_name[table.name] = table
    index_by_name: dict[str, Index] = {}
    for index in indexes:
        if index.name in index_by_name:
            raise SchemaValidationError("duplicate_index", f"index {index.name!r} is defined more than once")
        table = by_name.get(index.table)
        if table is None:
            raise SchemaValidationError("unknown_table", f"index {index.name!r} is on unknown table {index.table!r}")
        if not index.columns:
            raise SchemaValidationError("invalid_constraint", f"index {index.name!r} lists no columns")
        for column in index.columns:
            if table.column(column) is None:
                raise SchemaValidationError(
                    "unknown_column", f"index {index.name!r} uses unknown column {column!r} of {table.name!r}"
                )
        index_by_name[index.name] = index
    resolved = []
    for name in sorted(by_name):
        table = by_name[name]
        constraints = [
            _resolve_foreign_key(table, c, by_name, index_by_name.values()) if c.kind == FOREIGN_KEY else c
            for c in table.constraints
        ]
        resolved.append(replace(table, constraints=tuple(sorted(constraints, key=lambda c: c.name))))
    return Schema(tuple(resolved), tuple(index_by_name[name] for name in sorted(index_by_name)))


def parse_schema(ddl: str) -> Schema:
    """Parse ``CREATE TABLE``/``CREATE INDEX`` DDL into a validated :class:`Schema`."""
    tables, indexes = _Parser(ddl).statements()
    return build_schema(tables, indexes)
