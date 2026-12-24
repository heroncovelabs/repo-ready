"""Parse SQL DDL into a normalized, validated table/column/index/constraint model.

:func:`parse_ddl` accepts a script of ``CREATE TABLE`` and ``CREATE [UNIQUE]
INDEX`` statements (PostgreSQL-flavoured) and returns a :class:`Schema`:

- identifiers are case-folded to lower case, with ``"double"``, ```back```
  and ``[bracket]`` quoting removed;
- column types are upper-cased with common aliases folded (``INT`` becomes
  ``INTEGER``, ``CHARACTER VARYING`` becomes ``VARCHAR`` and so on);
- column-level ``PRIMARY KEY``, ``UNIQUE``, ``REFERENCES`` and ``CHECK``
  clauses become table constraints, unnamed constraints get PostgreSQL-style
  default names and primary-key columns are always ``NOT NULL``;
- ``DEFAULT`` and ``CHECK`` expressions are re-rendered from tokens, so
  spacing and keyword case do not matter.

Every model object validates itself on construction and raises
:class:`SchemaValidationError` (or its subclass :class:`DDLParseError` for
syntax problems) with a machine-readable ``code`` instead of returning a
partial schema. Only the Python standard library is used and tables,
indexes and constraints are kept sorted by name, so results are deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import NamedTuple

__all__ = [
    "CONSTRAINT_KINDS",
    "Column",
    "Constraint",
    "DDLParseError",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "parse_ddl",
    "quote_identifier",
    "render_column",
    "render_constraint",
    "render_create_index",
    "render_create_table",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"

CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY, CHECK)


class SchemaValidationError(ValueError):
    """A schema definition is invalid; ``code`` names the failed rule."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class DDLParseError(SchemaValidationError):
    """The DDL text could not be parsed."""

    def __init__(self, message: str) -> None:
        super().__init__("parse_error", message)


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class Constraint:
    """A table constraint; ``ref_*`` fields apply to foreign keys only.

    ``expression`` holds the body of a ``CHECK`` constraint and ``actions``
    the normalized ``ON DELETE``/``ON UPDATE`` clauses of a foreign key.
    """

    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    expression: str | None = None
    actions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Index:
    """An index; each ``columns`` entry is a column name, optionally suffixed ``" DESC"``."""

    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(entry.split(" ", 1)[0] for entry in self.columns)


@dataclass(frozen=True)
class Table:
    """A table: columns keep declaration order, constraints are sorted by name."""

    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def __post_init__(self) -> None:
        if not self.columns:
            raise SchemaValidationError("invalid_table", f"table {self.name!r} has no columns")
        seen: set[str] = set()
        for column in self.columns:
            if column.name in seen:
                raise SchemaValidationError(
                    "duplicate_column", f"column {column.name!r} is defined twice in table {self.name!r}"
                )
            seen.add(column.name)

        constraint_names: set[str] = set()
        primary_keys = 0
        for constraint in self.constraints:
            if constraint.kind not in CONSTRAINT_KINDS:
                raise SchemaValidationError(
                    "invalid_constraint", f"constraint {constraint.name!r} has unknown kind {constraint.kind!r}"
                )
            if constraint.name in constraint_names:
                raise SchemaValidationError(
                    "duplicate_constraint",
                    f"constraint {constraint.name!r} is defined twice in table {self.name!r}",
                )
            constraint_names.add(constraint.name)
            primary_keys += constraint.kind == PRIMARY_KEY
            for column_name in constraint.columns:
                if column_name not in seen:
                    raise SchemaValidationError(
                        "invalid_constraint",
                        f"constraint {constraint.name!r} references unknown column "
                        f"{self.name}.{column_name}",
                    )
        if primary_keys > 1:
            raise SchemaValidationError("duplicate_primary_key", f"table {self.name!r} has more than one primary key")

        key_columns = {name for c in self.constraints if c.kind == PRIMARY_KEY for name in c.columns}
        columns = tuple(replace(c, nullable=False) if c.name in key_columns else c for c in self.columns)
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "constraints", tuple(sorted(self.constraints, key=lambda c: c.name)))

    def column(self, name: str) -> Column | None:
        return next((c for c in self.columns if c.name == name), None)

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)


@dataclass(frozen=True)
class Schema:
    """A validated set of tables and indexes, each sorted by name."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def __post_init__(self) -> None:
        tables: dict[str, Table] = {}
        for table in self.tables:
            if table.name in tables:
                raise SchemaValidationError("duplicate_table", f"table {table.name!r} is defined twice")
            tables[table.name] = table

        index_names: set[str] = set()
        for index in self.indexes:
            if index.name in index_names:
                raise SchemaValidationError("duplicate_index", f"index {index.name!r} is defined twice")
            index_names.add(index.name)
            table = tables.get(index.table)
            if table is None:
                raise SchemaValidationError(
                    "invalid_index", f"index {index.name!r} is on unknown table {index.table!r}"
                )
            for column_name in index.column_names:
                if column_name not in table.column_names:
                    raise SchemaValidationError(
                        "invalid_index", f"index {index.name!r} references unknown column {index.table}.{column_name}"
                    )

        for table in self.tables:
            for constraint in table.constraints:
                if constraint.kind == FOREIGN_KEY:
                    self._check_foreign_key(table, constraint, tables)

        object.__setattr__(self, "tables", tuple(sorted(self.tables, key=lambda t: t.name)))
        object.__setattr__(self, "indexes", tuple(sorted(self.indexes, key=lambda i: i.name)))

    def _check_foreign_key(self, table: Table, constraint: Constraint, tables: dict[str, Table]) -> None:
        label = f"foreign key {constraint.name!r} on table {table.name!r}"
        target = tables.get(constraint.ref_table or "")
        if target is None:
            raise SchemaValidationError("invalid_foreign_key", f"{label} references unknown table {constraint.ref_table!r}")
        if len(constraint.ref_columns) != len(constraint.columns):
            raise SchemaValidationError(
                "invalid_foreign_key", f"{label} has {len(constraint.columns)} columns but references "
                f"{len(constraint.ref_columns)}"
            )
        for column_name in constraint.ref_columns:
            if column_name not in target.column_names:
                raise SchemaValidationError(
                    "invalid_foreign_key", f"{label} references unknown column {target.name}.{column_name}"
                )
        keys = {frozenset(c.columns) for c in target.constraints if c.kind in (PRIMARY_KEY, UNIQUE)}
        keys.update(frozenset(i.column_names) for i in self.indexes if i.table == target.name and i.unique)
        if frozenset(constraint.ref_columns) not in keys:
            raise SchemaValidationError(
                "invalid_foreign_key",
                f"{label} references {target.name}({', '.join(constraint.ref_columns)}), "
                "which is not a primary key or unique key",
            )

    def table(self, name: str) -> Table | None:
        return next((t for t in self.tables if t.name == name), None)

    def indexes_on(self, table_name: str) -> tuple[Index, ...]:
        return tuple(i for i in self.indexes if i.table == table_name)


# ---------------------------------------------------------------------------
# Rendering


_PLAIN_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_$]*\Z")


def quote_identifier(name: str) -> str:
    if _PLAIN_IDENTIFIER.match(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def _identifier_list(names: tuple[str, ...]) -> str:
    return "(" + ", ".join(quote_identifier(n) for n in names) + ")"


def render_column(column: Column) -> str:
    parts = [quote_identifier(column.name), column.type]
    if not column.nullable:
        parts.append("NOT NULL")
    if column.default is not None:
        parts.append(f"DEFAULT {column.default}")
    return " ".join(parts)


def render_constraint(constraint: Constraint) -> str:
    head = f"CONSTRAINT {quote_identifier(constraint.name)}"
    if constraint.kind == PRIMARY_KEY:
        return f"{head} PRIMARY KEY {_identifier_list(constraint.columns)}"
    if constraint.kind == UNIQUE:
        return f"{head} UNIQUE {_identifier_list(constraint.columns)}"
    if constraint.kind == CHECK:
        return f"{head} CHECK ({constraint.expression})"
    text = (
        f"{head} FOREIGN KEY {_identifier_list(constraint.columns)} REFERENCES "
        f"{quote_identifier(constraint.ref_table or '')} {_identifier_list(constraint.ref_columns)}"
    )
    return " ".join((text, *constraint.actions))


def render_create_table(table: Table, include_foreign_keys: bool = True) -> str:
    parts = [render_column(c) for c in table.columns]
    parts.extend(
        render_constraint(c) for c in table.constraints if include_foreign_keys or c.kind != FOREIGN_KEY
    )
    return f"CREATE TABLE {quote_identifier(table.name)} ({', '.join(parts)});"


def render_create_index(index: Index) -> str:
    columns = ", ".join(
        " ".join((quote_identifier(name), *rest))
        for name, *rest in (entry.split(" ", 1) for entry in index.columns)
    )
    unique = "UNIQUE " if index.unique else ""
    return f"CREATE {unique}INDEX {quote_identifier(index.name)} ON {quote_identifier(index.table)} ({columns});"


# ---------------------------------------------------------------------------
# Parsing


class _Token(NamedTuple):
    kind: str  # "word", "ident" (quoted identifier), "string", "number" or "symbol"
    value: str
    pos: int


_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+|--[^\n]*|/\*.*?\*/)
  | (?P<string>'(?:[^']|'')*')
  | (?P<ident>"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\])
  | (?P<number>\d+(?:\.\d+)?)
  | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
  | (?P<symbol>::|<>|[<>!]=|\|\||[^\s\w])
    """,
    re.VERBOSE | re.DOTALL,
)

_UNTERMINATED = {"'": "string literal", '"': "quoted identifier", "`": "quoted identifier", "[": "quoted identifier"}

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "DECIMAL": "NUMERIC",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
}

# Words that end a column type and start a column constraint.
_COLUMN_KEYWORDS = frozenset({"NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK", "CONSTRAINT"})
_TABLE_CONSTRAINT_KEYWORDS = ("CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK")
_FK_ACTIONS = (("CASCADE",), ("RESTRICT",), ("SET", "NULL"), ("SET", "DEFAULT"), ("NO", "ACTION"))


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        assert match is not None  # the symbol alternative matches any non-space character
        kind = match.lastgroup or ""
        value = match.group()
        if kind == "symbol" and value in _UNTERMINATED:
            raise DDLParseError(f"unterminated {_UNTERMINATED[value]} at offset {pos}")
        if kind == "symbol" and text.startswith("/*", pos):
            raise DDLParseError(f"unterminated comment at offset {pos}")
        if kind == "ident":
            if value[0] == '"':
                value = value[1:-1].replace('""', '"')
            else:
                value = value[1:-1]
        if kind != "space":
            tokens.append(_Token(kind, value, pos))
        pos = match.end()
    return tokens


def _render_expression(tokens: list[_Token]) -> str:
    """Render expression tokens canonically: lower-case words, single spaces, tight parentheses."""
    out = ""
    previous: _Token | None = None
    for token in tokens:
        value = token.value.lower() if token.kind == "word" else token.value
        if token.kind == "ident":
            value = quote_identifier(value.lower())
        tight = previous is None or token.value in (")", ",", ".", "::") or previous.value in ("(", ".", "::")
        if token.value == "(" and previous is not None and previous.kind in ("word", "ident"):
            tight = True
        out += value if tight else " " + value
        previous = token
    return out


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _tokenize(text)
        self._pos = 0

    # -- token helpers -----------------------------------------------------

    def _peek(self, offset: int = 0) -> _Token | None:
        index = self._pos + offset
        return self._tokens[index] if index < len(self._tokens) else None

    def _error(self, message: str) -> DDLParseError:
        token = self._peek()
        where = f"near {token.value!r} at offset {token.pos}" if token else "at end of input"
        return DDLParseError(f"{message} {where}")

    def _next(self) -> _Token:
        token = self._peek()
        if token is None:
            raise self._error("unexpected end of input")
        self._pos += 1
        return token

    def _at_keyword(self, *words: str) -> bool:
        for offset, word in enumerate(words):
            token = self._peek(offset)
            if token is None or token.kind != "word" or token.value.upper() != word:
                return False
        return True

    def _accept_keyword(self, *words: str) -> bool:
        if self._at_keyword(*words):
            self._pos += len(words)
            return True
        return False

    def _expect_keyword(self, *words: str) -> None:
        if not self._accept_keyword(*words):
            raise self._error(f"expected {' '.join(words)}")

    def _at_symbol(self, symbol: str) -> bool:
        token = self._peek()
        return token is not None and token.kind == "symbol" and token.value == symbol

    def _accept_symbol(self, symbol: str) -> bool:
        if self._at_symbol(symbol):
            self._pos += 1
            return True
        return False

    def _expect_symbol(self, symbol: str) -> None:
        if not self._accept_symbol(symbol):
            raise self._error(f"expected {symbol!r}")

    def _identifier(self) -> str:
        token = self._peek()
        if token is None or token.kind not in ("word", "ident") or not token.value:
            raise self._error("expected identifier")
        self._pos += 1
        return token.value.lower()

    def _identifiers(self) -> tuple[str, ...]:
        self._expect_symbol("(")
        names = [self._identifier()]
        while self._accept_symbol(","):
            names.append(self._identifier())
        self._expect_symbol(")")
        return tuple(names)

    def _balanced(self) -> list[_Token]:
        """Consume a parenthesized group and return its tokens, outer parentheses included."""
        self._expect_symbol("(")
        tokens = [self._tokens[self._pos - 1]]
        depth = 1
        while depth:
            token = self._next()
            if token.kind == "symbol":
                depth += {"(": 1, ")": -1}.get(token.value, 0)
            tokens.append(token)
        return tokens

    # -- statements --------------------------------------------------------

    def parse(self) -> Schema:
        tables: list[Table] = []
        indexes: list[Index] = []
        while self._peek() is not None:
            if self._accept_symbol(";"):
                continue
            if self._accept_keyword("CREATE", "TABLE"):
                tables.append(self._create_table())
            elif self._accept_keyword("CREATE") and (self._at_keyword("UNIQUE") or self._at_keyword("INDEX")):
                indexes.append(self._create_index())
            else:
                raise self._error("unsupported statement; expected CREATE TABLE or CREATE INDEX")
            if self._peek() is not None:
                self._expect_symbol(";")
        return Schema(tables=tuple(tables), indexes=tuple(indexes))

    def _create_table(self) -> Table:
        self._accept_keyword("IF", "NOT", "EXISTS")
        name = self._identifier()
        self._expect_symbol("(")
        columns: list[Column] = []
        constraints: list[Constraint] = []
        while True:
            if any(self._at_keyword(word) for word in _TABLE_CONSTRAINT_KEYWORDS):
                constraints.append(self._table_constraint())
            else:
                column, column_constraints = self._column()
                columns.append(column)
                constraints.extend(column_constraints)
            if not self._accept_symbol(","):
                break
        self._expect_symbol(")")
        return Table(name=name, columns=tuple(columns), constraints=_name_constraints(name, constraints))

    def _column(self) -> tuple[Column, list[Constraint]]:
        name = self._identifier()
        column_type = self._type()
        nullable = True
        default: str | None = None
        constraints: list[Constraint] = []
        while not (self._at_symbol(",") or self._at_symbol(")")):
            constraint_name = self._identifier() if self._accept_keyword("CONSTRAINT") else ""
            if self._accept_keyword("NOT", "NULL"):
                nullable = False
            elif self._accept_keyword("NULL"):
                nullable = True
            elif self._accept_keyword("DEFAULT"):
                default = self._default_expression()
            elif self._accept_keyword("PRIMARY", "KEY"):
                constraints.append(Constraint(constraint_name, PRIMARY_KEY, (name,)))
            elif self._accept_keyword("UNIQUE"):
                constraints.append(Constraint(constraint_name, UNIQUE, (name,)))
            elif self._accept_keyword("REFERENCES"):
                ref_table, ref_columns, actions = self._references()
                constraints.append(Constraint(constraint_name, FOREIGN_KEY, (name,), ref_table, ref_columns, None, actions))
            elif self._accept_keyword("CHECK"):
                constraints.append(Constraint(constraint_name, CHECK, (name,), expression=self._check_expression()))
            else:
                raise self._error(f"unexpected token in definition of column {name!r}")
        return Column(name=name, type=column_type, nullable=nullable, default=default), constraints

    def _type(self) -> str:
        words: list[str] = []
        while (token := self._peek()) is not None and token.kind == "word" and token.value.upper() not in _COLUMN_KEYWORDS:
            words.append(token.value.upper())
            self._pos += 1
        if not words:
            raise self._error("expected column type")
        text = _TYPE_ALIASES.get(" ".join(words), " ".join(words))
        if self._accept_symbol("("):
            args = [self._type_argument()]
            while self._accept_symbol(","):
                args.append(self._type_argument())
            self._expect_symbol(")")
            text += "(" + ", ".join(args) + ")"
            while (token := self._peek()) is not None and token.kind == "word" and token.value.upper() not in _COLUMN_KEYWORDS:
                text += " " + token.value.upper()
                self._pos += 1
        return text

    def _type_argument(self) -> str:
        token = self._next()
        if token.kind not in ("number", "word"):
            raise DDLParseError(f"invalid type argument {token.value!r} at offset {token.pos}")
        return token.value.upper()

    def _default_expression(self) -> str:
        if self._at_symbol("("):
            return _render_expression(self._balanced())
        tokens = [self._next()]
        if tokens[0].kind == "symbol" and tokens[0].value in ("+", "-"):
            tokens.append(self._next())
        if tokens[-1].kind == "symbol":
            raise DDLParseError(f"invalid DEFAULT expression at offset {tokens[-1].pos}")
        if tokens[-1].kind == "word" and self._at_symbol("("):
            tokens.extend(self._balanced())
        return _render_expression(tokens)

    def _check_expression(self) -> str:
        tokens = self._balanced()[1:-1]
        if not tokens:
            raise self._error("empty CHECK expression")
        return _render_expression(tokens)

    def _references(self) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
        ref_table = self._identifier()
        if not self._at_symbol("("):
            raise self._error("REFERENCES must list the target columns")
        ref_columns = self._identifiers()
        actions: list[str] = []
        while self._accept_keyword("ON"):
            if self._accept_keyword("DELETE"):
                event = "ON DELETE"
            else:
                self._expect_keyword("UPDATE")
                event = "ON UPDATE"
            action = next((words for words in _FK_ACTIONS if self._accept_keyword(*words)), None)
            if action is None:
                raise self._error("expected a foreign key action")
            actions.append(f"{event} {' '.join(action)}")
        return ref_table, ref_columns, tuple(sorted(actions))

    def _table_constraint(self) -> Constraint:
        name = self._identifier() if self._accept_keyword("CONSTRAINT") else ""
        if self._accept_keyword("PRIMARY", "KEY"):
            return Constraint(name, PRIMARY_KEY, self._identifiers())
        if self._accept_keyword("UNIQUE"):
            return Constraint(name, UNIQUE, self._identifiers())
        if self._accept_keyword("FOREIGN", "KEY"):
            columns = self._identifiers()
            self._expect_keyword("REFERENCES")
            ref_table, ref_columns, actions = self._references()
            return Constraint(name, FOREIGN_KEY, columns, ref_table, ref_columns, None, actions)
        self._expect_keyword("CHECK")
        return Constraint(name, CHECK, expression=self._check_expression())

    def _create_index(self) -> Index:
        unique = self._accept_keyword("UNIQUE")
        self._expect_keyword("INDEX")
        self._accept_keyword("IF", "NOT", "EXISTS")
        name = self._identifier()
        self._expect_keyword("ON")
        table = self._identifier()
        self._expect_symbol("(")
        columns = [self._index_column()]
        while self._accept_symbol(","):
            columns.append(self._index_column())
        self._expect_symbol(")")
        return Index(name=name, table=table, columns=tuple(columns), unique=unique)

    def _index_column(self) -> str:
        name = self._identifier()
        if self._accept_keyword("DESC"):
            return f"{name} DESC"
        self._accept_keyword("ASC")
        return name


_DEFAULT_SUFFIX = {PRIMARY_KEY: "pkey", UNIQUE: "key", FOREIGN_KEY: "fkey", CHECK: "check"}


def _name_constraints(table: str, constraints: list[Constraint]) -> tuple[Constraint, ...]:
    """Give unnamed constraints PostgreSQL-style names, numbering clashes deterministically."""
    used = {c.name for c in constraints if c.name}
    named: list[Constraint] = []
    for constraint in constraints:
        if not constraint.name:
            columns = () if constraint.kind == PRIMARY_KEY else constraint.columns
            base = "_".join((table, *columns, _DEFAULT_SUFFIX[constraint.kind]))
            name, counter = base, 0
            while name in used:
                counter += 1
                name = f"{base}{counter}"
            used.add(name)
            constraint = replace(constraint, name=name)
        named.append(constraint)
    return tuple(named)


def parse_ddl(text: str) -> Schema:
    """Parse a DDL script into a validated :class:`Schema`."""
    return _Parser(text).parse()
