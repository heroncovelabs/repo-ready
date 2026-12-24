"""Parse SQL DDL into a normalized, validated table/column/index/constraint model.

:func:`parse_schema` accepts a PostgreSQL-flavoured subset of DDL:

- ``CREATE TABLE [IF NOT EXISTS] name (...)`` with column definitions
  (``NOT NULL``, ``NULL``, ``DEFAULT expr``, ``PRIMARY KEY``, ``UNIQUE``,
  ``REFERENCES table [(columns)]``, ``CHECK (expr)``, each optionally
  introduced by ``CONSTRAINT name``) and table constraints
  (``PRIMARY KEY``, ``UNIQUE``, ``FOREIGN KEY ... REFERENCES ...`` with
  ``ON DELETE``/``ON UPDATE`` actions, ``CHECK``);
- ``CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table (columns)``.

Normalization makes equivalent DDL compare equal: unquoted identifiers are
lower-cased, types are upper-cased with common aliases folded (``INT`` ->
``INTEGER``, ``BOOL`` -> ``BOOLEAN``, ...), ``DEFAULT NULL`` and
``ON DELETE NO ACTION`` are dropped, primary-key columns become ``NOT NULL``,
unnamed constraints get PostgreSQL-style names (``users_pkey``,
``orders_user_id_fkey``) and a foreign key without referenced columns targets
the referenced table's primary key. Tables, indexes and constraints are
sorted by name, so the model is deterministic.

Text outside the subset raises :class:`DDLParseError`; a structurally invalid
schema raises :class:`SchemaValidationError` whose ``code`` is one of
:data:`VALIDATION_CODES`. Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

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
    "build_schema",
    "parse_schema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
CHECK = "check"
FOREIGN_KEY = "foreign_key"

# Constraint kinds in dependency order: foreign keys rely on primary/unique keys.
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, CHECK, FOREIGN_KEY)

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


class SchemaError(ValueError):
    """Base class for every error raised while building a schema."""


class DDLParseError(SchemaError):
    """The DDL text is outside the supported subset of SQL."""


class SchemaValidationError(SchemaError):
    """The schema is structurally invalid; ``code`` is one of :data:`VALIDATION_CODES`."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class Column:
    """A table column; ``default`` is the normalized default expression, if any."""

    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class Constraint:
    """A named table constraint of one of :data:`CONSTRAINT_KINDS`.

    ``ref_table``, ``ref_columns``, ``on_delete`` and ``on_update`` apply to
    foreign keys only and ``expression`` to checks only.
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
    """A named index over ``columns`` of ``table``."""

    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False


@dataclass(frozen=True)
class Table:
    """A table with its columns in declaration order and constraints sorted by name."""

    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    def constraint(self, name: str) -> Constraint | None:
        return next((constraint for constraint in self.constraints if constraint.name == name), None)

    @property
    def primary_key(self) -> Constraint | None:
        return next((constraint for constraint in self.constraints if constraint.kind == PRIMARY_KEY), None)


@dataclass(frozen=True)
class Schema:
    """A validated schema; tables and indexes are sorted by name."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)

    def index(self, name: str) -> Index | None:
        return next((index for index in self.indexes if index.name == name), None)


def parse_schema(ddl: str) -> Schema:
    """Parse ``ddl`` into a validated, normalized :class:`Schema`."""
    tables, indexes = _Parser(_tokenize(ddl)).parse()
    return build_schema(tables, indexes)


def build_schema(tables: Iterable[Table], indexes: Iterable[Index] = ()) -> Schema:
    """Validate ``tables`` and ``indexes`` and return them as a normalized :class:`Schema`."""
    by_name: dict[str, Table] = {}
    for table in tables:
        if table.name in by_name:
            raise SchemaValidationError("duplicate_table", f"table {table.name!r} is defined more than once")
        by_name[table.name] = _normalize_table(table)

    index_by_name: dict[str, Index] = {}
    for index in indexes:
        if index.name in index_by_name:
            raise SchemaValidationError("duplicate_index", f"index {index.name!r} is defined more than once")
        table = by_name.get(index.table)
        if table is None:
            raise SchemaValidationError("unknown_table", f"index {index.name!r} is on unknown table {index.table!r}")
        _require_columns(table, index.columns, f"index {index.name!r}")
        index_by_name[index.name] = index

    unique_keys: dict[str, set[frozenset[str]]] = {name: set() for name in by_name}
    for table in by_name.values():
        for constraint in table.constraints:
            if constraint.kind in (PRIMARY_KEY, UNIQUE):
                unique_keys[table.name].add(frozenset(constraint.columns))
    for index in index_by_name.values():
        if index.unique:
            unique_keys[index.table].add(frozenset(index.columns))

    resolved = []
    for table in by_name.values():
        constraints = tuple(
            _resolve_foreign_key(table, constraint, by_name, unique_keys) if constraint.kind == FOREIGN_KEY else constraint
            for constraint in table.constraints
        )
        resolved.append(replace(table, constraints=constraints))
    return Schema(
        tables=tuple(sorted(resolved, key=lambda table: table.name)),
        indexes=tuple(sorted(index_by_name.values(), key=lambda index: index.name)),
    )


def _normalize_table(table: Table) -> Table:
    seen: set[str] = set()
    for column in table.columns:
        if column.name in seen:
            raise SchemaValidationError(
                "duplicate_column", f"column {column.name!r} is defined more than once in table {table.name!r}"
            )
        seen.add(column.name)

    names: set[str] = set()
    primary_keys = 0
    for constraint in table.constraints:
        if constraint.name in names:
            raise SchemaValidationError(
                "duplicate_constraint",
                f"constraint {constraint.name!r} is defined more than once in table {table.name!r}",
            )
        names.add(constraint.name)
        primary_keys += constraint.kind == PRIMARY_KEY
        _require_columns(table, constraint.columns, f"constraint {constraint.name!r}")
    if primary_keys > 1:
        raise SchemaValidationError("multiple_primary_keys", f"table {table.name!r} declares more than one primary key")

    key_columns = table.primary_key.columns if table.primary_key else ()
    columns = tuple(replace(column, nullable=False) if column.name in key_columns else column for column in table.columns)
    constraints = tuple(sorted(table.constraints, key=lambda constraint: constraint.name))
    return replace(table, columns=columns, constraints=constraints)


def _require_columns(table: Table, columns: Iterable[str], owner: str) -> None:
    for name in columns:
        if table.column(name) is None:
            raise SchemaValidationError("unknown_column", f"{owner} uses unknown column {table.name}.{name}")


def _resolve_foreign_key(
    table: Table, foreign_key: Constraint, tables: dict[str, Table], unique_keys: dict[str, set[frozenset[str]]]
) -> Constraint:
    owner = f"foreign key {table.name}.{foreign_key.name}"
    target = tables.get(foreign_key.ref_table or "")
    if target is None:
        raise SchemaValidationError("invalid_foreign_key", f"{owner} references unknown table {foreign_key.ref_table!r}")
    ref_columns = foreign_key.ref_columns
    if not ref_columns:
        if target.primary_key is None:
            raise SchemaValidationError("invalid_foreign_key", f"{owner} references {target.name!r}, which has no primary key")
        ref_columns = target.primary_key.columns
    for name in ref_columns:
        if target.column(name) is None:
            raise SchemaValidationError("invalid_foreign_key", f"{owner} references unknown column {target.name}.{name}")
    if len(ref_columns) != len(foreign_key.columns):
        raise SchemaValidationError(
            "invalid_foreign_key", f"{owner} has {len(foreign_key.columns)} columns but references {len(ref_columns)}"
        )
    if frozenset(ref_columns) not in unique_keys[target.name]:
        raise SchemaValidationError(
            "invalid_foreign_key", f"{owner} references {target.name}({', '.join(ref_columns)}), which is not a unique key"
        )
    return replace(foreign_key, ref_columns=ref_columns)


_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+)
    |(?P<line_comment>--[^\n]*)
    |(?P<block_comment>/\*.*?\*/)
    |(?P<string>'(?:[^']|'')*')
    |(?P<quoted>"(?:[^"]|"")*"|`[^`]*`)
    |(?P<number>\d+(?:\.\d+)?)
    |(?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    |(?P<symbol>::|<=|>=|<>|!=|\|\||[^\s\w])
    """,
    re.VERBOSE | re.DOTALL,
)

_SKIPPED_TOKENS = frozenset({"space", "line_comment", "block_comment"})

# Longest aliases first so "CHARACTER VARYING" wins over "CHARACTER".
_TYPE_ALIASES = (
    ("CHARACTER VARYING", "VARCHAR"),
    ("CHARACTER", "CHAR"),
    ("DECIMAL", "NUMERIC"),
    ("FLOAT8", "DOUBLE PRECISION"),
    ("FLOAT4", "REAL"),
    ("BOOL", "BOOLEAN"),
    ("INT2", "SMALLINT"),
    ("INT4", "INTEGER"),
    ("INT8", "BIGINT"),
    ("INT", "INTEGER"),
)

_COLUMN_CONSTRAINT_WORDS = frozenset({"CONSTRAINT", "NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK"})
_TABLE_CONSTRAINT_WORDS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"})
_FK_ACTIONS = ("CASCADE", "RESTRICT", "NO ACTION", "SET NULL", "SET DEFAULT")


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str

    @property
    def keyword(self) -> str:
        return self.text.upper() if self.kind == "word" else ""


def _tokenize(ddl: str) -> list[_Token]:
    tokens = []
    pos = 0
    while pos < len(ddl):
        match = _TOKEN_RE.match(ddl, pos)
        if match is None:
            raise DDLParseError(f"unexpected character {ddl[pos]!r} at offset {pos}")
        kind, text = match.lastgroup or "", match.group()
        if kind == "symbol" and (text in "'\"`" or ddl.startswith("/*", pos)):
            raise DDLParseError(f"unterminated quote or comment at offset {pos}")
        if kind not in _SKIPPED_TOKENS:
            tokens.append(_Token(kind, text))
        pos = match.end()
    return tokens


def _render(tokens: Iterable[_Token], upper: bool = False) -> str:
    """Join tokens into canonical text; unquoted words are upper- or lower-cased."""
    out = ""
    previous: _Token | None = None
    for token in tokens:
        text = (token.text.upper() if upper else token.text.lower()) if token.kind == "word" else token.text
        if previous is not None and not (
            text in (")", ",", "]")
            or previous.text in ("(", "[")
            or (text in ("(", "[") and previous.kind in ("word", "quoted"))
        ):
            out += " "
        out += text
        previous = token
    return out


def _normalize_type(text: str) -> str:
    for alias, canonical in _TYPE_ALIASES:
        if text == alias or text.startswith(alias + "(") or text.startswith(alias + " "):
            return canonical + text[len(alias) :]
    return text


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def parse(self) -> tuple[list[Table], list[Index]]:
        tables: list[Table] = []
        indexes: list[Index] = []
        while self._peek() is not None:
            if self._accept_symbol(";"):
                continue
            self._expect_keyword("CREATE")
            unique = self._accept_keyword("UNIQUE")
            if self._accept_keyword("INDEX"):
                indexes.append(self._index(unique))
            elif not unique and self._accept_keyword("TABLE"):
                tables.append(self._table())
            else:
                raise self._error("expected TABLE or INDEX")
            if self._peek() is not None:
                self._expect_symbol(";")
        return tables, indexes

    def _table(self) -> Table:
        self._accept_keyword("IF", "NOT", "EXISTS")
        name = self._identifier()
        columns: list[Column] = []
        constraints: list[Constraint] = []
        self._expect_symbol("(")
        while True:
            token = self._peek()
            if token is not None and token.keyword in _TABLE_CONSTRAINT_WORDS:
                constraints.append(self._table_constraint())
            else:
                columns.append(self._column(constraints))
            if not self._accept_symbol(","):
                break
        self._expect_symbol(")")
        return Table(name, tuple(columns), _name_constraints(name, constraints))

    def _column(self, constraints: list[Constraint]) -> Column:
        name = self._identifier()
        type_tokens = self._collect_until(_COLUMN_CONSTRAINT_WORDS)
        if not type_tokens:
            raise self._error(f"expected a type for column {name!r}")
        data_type = _normalize_type(_render(type_tokens, upper=True))
        nullable = True
        default = None
        while True:
            constraint_name = self._identifier() if self._accept_keyword("CONSTRAINT") else ""
            if self._accept_keyword("NOT", "NULL"):
                nullable = False
            elif self._accept_keyword("NULL"):
                nullable = True
            elif self._accept_keyword("DEFAULT"):
                default = None if self._accept_keyword("NULL") else self._default_expression()
            elif self._accept_keyword("PRIMARY", "KEY"):
                constraints.append(Constraint(constraint_name, PRIMARY_KEY, (name,)))
            elif self._accept_keyword("UNIQUE"):
                constraints.append(Constraint(constraint_name, UNIQUE, (name,)))
            elif self._accept_keyword("REFERENCES"):
                constraints.append(self._references(constraint_name, (name,)))
            elif self._accept_keyword("CHECK"):
                constraints.append(Constraint(constraint_name, CHECK, (name,), expression=_render(self._parenthesized())))
            elif constraint_name:
                raise self._error(f"expected a constraint after CONSTRAINT {constraint_name}")
            else:
                return Column(name, data_type, nullable, default)

    def _default_expression(self) -> str:
        tokens = self._collect_until(_COLUMN_CONSTRAINT_WORDS)
        if not tokens:
            raise self._error("expected a DEFAULT expression")
        return _render(tokens)

    def _table_constraint(self) -> Constraint:
        name = self._identifier() if self._accept_keyword("CONSTRAINT") else ""
        if self._accept_keyword("PRIMARY", "KEY"):
            return Constraint(name, PRIMARY_KEY, self._identifier_list())
        if self._accept_keyword("UNIQUE"):
            return Constraint(name, UNIQUE, self._identifier_list())
        if self._accept_keyword("FOREIGN", "KEY"):
            columns = self._identifier_list()
            self._expect_keyword("REFERENCES")
            return self._references(name, columns)
        if self._accept_keyword("CHECK"):
            return Constraint(name, CHECK, expression=_render(self._parenthesized()))
        raise self._error("expected PRIMARY KEY, UNIQUE, FOREIGN KEY or CHECK")

    def _references(self, name: str, columns: tuple[str, ...]) -> Constraint:
        ref_table = self._identifier()
        token = self._peek()
        ref_columns = self._identifier_list() if token is not None and token.text == "(" else ()
        actions: dict[str, str | None] = {"DELETE": None, "UPDATE": None}
        while self._accept_keyword("ON"):
            event = self._advance().keyword
            if event not in actions:
                raise self._error("expected DELETE or UPDATE after ON")
            actions[event] = self._fk_action()
        return Constraint(
            name, FOREIGN_KEY, columns, ref_table, ref_columns, on_delete=actions["DELETE"], on_update=actions["UPDATE"]
        )

    def _fk_action(self) -> str | None:
        for action in _FK_ACTIONS:
            if self._accept_keyword(*action.split()):
                return None if action == "NO ACTION" else action
        raise self._error("expected a foreign-key action")

    def _index(self, unique: bool) -> Index:
        self._accept_keyword("IF", "NOT", "EXISTS")
        name = self._identifier()
        self._expect_keyword("ON")
        table = self._identifier()
        return Index(name, table, self._identifier_list(), unique)

    def _identifier(self) -> str:
        token = self._advance()
        if token.kind == "word":
            return token.text.lower()
        if token.kind == "quoted":
            body = token.text[1:-1]
            return body.replace('""', '"') if token.text.startswith('"') else body
        raise DDLParseError(f"expected an identifier, found {token.text!r}")

    def _identifier_list(self) -> tuple[str, ...]:
        self._expect_symbol("(")
        names = [self._identifier()]
        while self._accept_symbol(","):
            names.append(self._identifier())
        self._expect_symbol(")")
        return tuple(names)

    def _parenthesized(self) -> list[_Token]:
        self._expect_symbol("(")
        tokens = self._collect_until(frozenset())
        self._expect_symbol(")")
        return tokens

    def _collect_until(self, stop_words: frozenset[str]) -> list[_Token]:
        """Collect tokens up to a top-level ``,``, ``)``, ``;`` or stop word."""
        tokens: list[_Token] = []
        depth = 0
        while True:
            token = self._peek()
            if token is None:
                raise self._error("unbalanced parentheses")
            if depth == 0 and (token.text in (",", ")", ";") or token.keyword in stop_words):
                return tokens
            depth += {"(": 1, ")": -1}.get(token.text, 0) if token.kind == "symbol" else 0
            tokens.append(self._advance())

    def _peek(self, offset: int = 0) -> _Token | None:
        index = self._pos + offset
        return self._tokens[index] if index < len(self._tokens) else None

    def _advance(self) -> _Token:
        token = self._peek()
        if token is None:
            raise DDLParseError("unexpected end of DDL")
        self._pos += 1
        return token

    def _accept_keyword(self, *words: str) -> bool:
        for offset, word in enumerate(words):
            token = self._peek(offset)
            if token is None or token.keyword != word:
                return False
        self._pos += len(words)
        return True

    def _expect_keyword(self, *words: str) -> None:
        if not self._accept_keyword(*words):
            raise self._error(f"expected {' '.join(words)}")

    def _accept_symbol(self, symbol: str) -> bool:
        token = self._peek()
        if token is None or token.kind != "symbol" or token.text != symbol:
            return False
        self._pos += 1
        return True

    def _expect_symbol(self, symbol: str) -> None:
        if not self._accept_symbol(symbol):
            raise self._error(f"expected {symbol!r}")

    def _error(self, message: str) -> DDLParseError:
        token = self._peek()
        return DDLParseError(f"{message} near {token.text!r}" if token else f"{message} at end of DDL")


def _name_constraints(table: str, constraints: list[Constraint]) -> tuple[Constraint, ...]:
    """Give unnamed constraints PostgreSQL-style names that avoid explicit ones."""
    taken = {constraint.name for constraint in constraints if constraint.name}
    named = []
    for constraint in constraints:
        if not constraint.name:
            if constraint.kind == PRIMARY_KEY:
                base = f"{table}_pkey"
            else:
                suffix = {UNIQUE: "key", FOREIGN_KEY: "fkey", CHECK: "check"}[constraint.kind]
                base = "_".join((table, *constraint.columns, suffix))
            candidate, counter = base, 0
            while candidate in taken:
                counter += 1
                candidate = f"{base}{counter}"
            taken.add(candidate)
            constraint = replace(constraint, name=candidate)
        named.append(constraint)
    return tuple(named)
