"""Structured DDL parser and normalized SQL schema model.

:func:`parse_schema` turns a small, PostgreSQL-flavoured DDL subset into an
immutable :class:`Schema`:

* ``CREATE TABLE [IF NOT EXISTS] name (...)`` with column definitions (type,
  ``NULL``/``NOT NULL``, ``DEFAULT``, ``PRIMARY KEY``, ``UNIQUE``,
  ``REFERENCES``) and table constraints (``[CONSTRAINT name]`` followed by
  ``PRIMARY KEY``, ``UNIQUE`` or ``FOREIGN KEY ... REFERENCES``);
* ``CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table (columns)``.

Normalization makes equivalent definitions compare equal: unquoted
identifiers are lower-cased, type aliases are canonicalized (``INT`` becomes
``INTEGER``, ``CHARACTER VARYING`` becomes ``VARCHAR``), column-level key
clauses become named table constraints and primary-key columns are
``NOT NULL``.

Both failure modes fail closed and never return a partial schema: malformed
or unsupported syntax raises :class:`SchemaParseError`, structural problems
(duplicate names, unknown columns, invalid foreign keys) raise
:class:`SchemaValidationError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "DECIMAL": "NUMERIC",
    "CHARACTER VARYING": "VARCHAR",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
}

# Keywords that end a column's type and start one of its clauses.
_COLUMN_CLAUSE_KEYWORDS = frozenset(
    {"CONSTRAINT", "NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK", "COLLATE"}
)
_TABLE_CONSTRAINT_KEYWORDS = ("CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN")

_RESERVED_WORDS = frozenset(
    {
        "CHECK", "COLUMN", "CONSTRAINT", "CREATE", "DEFAULT", "FOREIGN", "FROM", "GROUP",
        "INDEX", "KEY", "LIMIT", "NOT", "NULL", "ORDER", "PRIMARY", "REFERENCES", "SELECT",
        "TABLE", "UNIQUE", "USER", "WHERE",
    }
)
_PLAIN_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]*")

_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    |(?P<qident>"(?:[^"]|"")*")
    |(?P<string>'(?:[^']|'')*')
    |(?P<number>\d+(?:\.\d+)?)
    |(?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    |(?P<punct>[(),;])
    |(?P<op>[-+*/<>=!:|.]+)
    """,
    re.VERBOSE | re.DOTALL,
)


class SchemaParseError(ValueError):
    """Raised when DDL text is malformed or uses unsupported syntax."""


class SchemaValidationError(ValueError):
    """Raised when a schema is structurally invalid.

    ``code`` is a stable machine-readable reason: ``duplicate_table``,
    ``duplicate_column``, ``duplicate_constraint``, ``duplicate_index``,
    ``multiple_primary_keys``, ``empty_table``, ``unknown_table``,
    ``unknown_column``, ``invalid_foreign_key`` or ``foreign_key_cycle``.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def quote_identifier(name: str) -> str:
    """Render ``name`` for SQL output, quoting only when required."""
    if _PLAIN_IDENTIFIER.fullmatch(name) and name.upper() not in _RESERVED_WORDS:
        return name
    return '"' + name.replace('"', '""') + '"'


def _column_list(columns: tuple[str, ...]) -> str:
    return "(" + ", ".join(quote_identifier(column) for column in columns) + ")"


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None

    def to_sql(self) -> str:
        parts = [quote_identifier(self.name), self.data_type]
        if not self.nullable:
            parts.append("NOT NULL")
        if self.default is not None:
            parts.append(f"DEFAULT {self.default}")
        return " ".join(parts)


@dataclass(frozen=True)
class Constraint:
    """A named ``PRIMARY KEY``, ``UNIQUE`` or ``FOREIGN KEY`` table constraint."""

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
            reference = f"{quote_identifier(self.ref_table or '')} {_column_list(self.ref_columns)}"
            body = f"FOREIGN KEY {columns} REFERENCES {reference}"
        return f"CONSTRAINT {quote_identifier(self.name)} {body}"


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    def to_sql(self) -> str:
        items = [column.to_sql() for column in self.columns]
        items.extend(constraint.to_sql() for constraint in self.constraints)
        return f"CREATE TABLE {quote_identifier(self.name)} ({', '.join(items)});"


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
            f"ON {quote_identifier(self.table)} {_column_list(self.columns)};"
        )


@dataclass(frozen=True)
class Schema:
    """A validated set of tables and indexes; construction fails closed."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def __post_init__(self) -> None:
        validate_schema(self)

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)


def validate_schema(schema: Schema) -> None:
    """Raise :class:`SchemaValidationError` on the first structural problem."""
    tables: dict[str, Table] = {}
    for table in schema.tables:
        if table.name in tables:
            raise SchemaValidationError("duplicate_table", f"table {table.name!r} is defined more than once")
        tables[table.name] = table
        _validate_table(table)

    unique_keys = {
        (table.name, frozenset(constraint.columns))
        for table in schema.tables
        for constraint in table.constraints
        if constraint.kind in (PRIMARY_KEY, UNIQUE)
    }
    index_names: set[str] = set()
    for index in schema.indexes:
        if index.name in index_names:
            raise SchemaValidationError("duplicate_index", f"index {index.name!r} is defined more than once")
        index_names.add(index.name)
        table = tables.get(index.table)
        if table is None:
            raise SchemaValidationError("unknown_table", f"index {index.name!r} is on unknown table {index.table!r}")
        _require_columns(table, index.columns, f"index {index.name!r}")
        if index.unique:
            unique_keys.add((index.table, frozenset(index.columns)))

    for table in schema.tables:
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                _validate_foreign_key(table, constraint, tables, unique_keys)


def _validate_table(table: Table) -> None:
    if not table.columns:
        raise SchemaValidationError("empty_table", f"table {table.name!r} has no columns")
    column_names: set[str] = set()
    for column in table.columns:
        if column.name in column_names:
            raise SchemaValidationError(
                "duplicate_column", f"column {table.name}.{column.name} is defined more than once"
            )
        column_names.add(column.name)

    constraint_names: set[str] = set()
    primary_keys = 0
    for constraint in table.constraints:
        if constraint.name in constraint_names:
            raise SchemaValidationError(
                "duplicate_constraint", f"constraint {constraint.name!r} on {table.name!r} is defined more than once"
            )
        constraint_names.add(constraint.name)
        primary_keys += constraint.kind == PRIMARY_KEY
        if primary_keys > 1:
            raise SchemaValidationError("multiple_primary_keys", f"table {table.name!r} has more than one primary key")
        _require_columns(table, constraint.columns, f"constraint {constraint.name!r}")


def _require_columns(table: Table, columns: tuple[str, ...], owner: str) -> None:
    if not columns:
        raise SchemaValidationError("unknown_column", f"{owner} lists no columns")
    for name in columns:
        if table.column(name) is None:
            raise SchemaValidationError("unknown_column", f"{owner} references unknown column {table.name}.{name}")


def _validate_foreign_key(
    table: Table,
    foreign_key: Constraint,
    tables: dict[str, Table],
    unique_keys: set[tuple[str, frozenset[str]]],
) -> None:
    owner = f"foreign key {foreign_key.name!r} on {table.name!r}"
    target = tables.get(foreign_key.ref_table or "")
    if target is None:
        raise SchemaValidationError(
            "invalid_foreign_key", f"{owner} references unknown table {foreign_key.ref_table!r}"
        )
    if len(foreign_key.ref_columns) != len(foreign_key.columns):
        raise SchemaValidationError("invalid_foreign_key", f"{owner} has mismatched column counts")
    for name in foreign_key.ref_columns:
        if target.column(name) is None:
            raise SchemaValidationError(
                "invalid_foreign_key", f"{owner} references unknown column {target.name}.{name}"
            )
    if (target.name, frozenset(foreign_key.ref_columns)) not in unique_keys:
        raise SchemaValidationError(
            "invalid_foreign_key", f"{owner} must reference a primary key or unique key of {target.name!r}"
        )


def parse_schema(sql: str) -> Schema:
    """Parse DDL text into a validated :class:`Schema`."""
    return _Parser(_tokenize(sql)).schema()


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    offset: int

    @property
    def keyword(self) -> str:
        return self.value.upper() if self.kind == "word" else ""


def _tokenize(sql: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(sql):
        match = _TOKEN_RE.match(sql, position)
        if match is None:
            raise SchemaParseError(f"unexpected character {sql[position]!r} at offset {position}")
        if match.lastgroup != "space":
            tokens.append(_Token(match.lastgroup or "", match.group(), position))
        position = match.end()
    return tokens


def _render_expression(tokens: list[_Token]) -> str:
    """Join expression tokens into canonical text (keywords upper-cased)."""
    text = ""
    for position, token in enumerate(tokens):
        value = token.value.upper() if token.kind == "word" else token.value
        previous = tokens[position - 1] if position else None
        before_previous = tokens[position - 2] if position > 1 else None
        unary_sign = (
            previous is not None
            and previous.value in ("-", "+")
            and (before_previous is None or before_previous.value in ("(", ","))
        )
        glued = (
            previous is None
            or previous.value == "("
            or value in (")", ",")
            or (value == "(" and previous.kind == "word")
            or unary_sign
        )
        text += value if glued else " " + value
    return text


def _auto_name(prefix: str, table: str, columns: tuple[str, ...]) -> str:
    return "_".join((prefix, table, *columns))


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._position = 0

    def schema(self) -> Schema:
        tables: list[Table] = []
        indexes: list[Index] = []
        while not self._at_end():
            if self._accept_punct(";"):
                continue
            self._expect_keyword("CREATE")
            if self._accept_keywords("TABLE"):
                tables.append(self._create_table())
            elif self._accept_keywords("UNIQUE"):
                self._expect_keyword("INDEX")
                indexes.append(self._create_index(unique=True))
            elif self._accept_keywords("INDEX"):
                indexes.append(self._create_index(unique=False))
            else:
                raise self._error("unsupported statement, expected CREATE TABLE or CREATE INDEX")
            if not self._at_end():
                self._expect_punct(";")
        return Schema(tuple(tables), tuple(indexes))

    def _create_table(self) -> Table:
        self._accept_keywords("IF", "NOT", "EXISTS")
        name = self._identifier()
        self._expect_punct("(")
        columns: list[Column] = []
        constraints: list[Constraint] = []
        while True:
            if self._peek_keyword() in _TABLE_CONSTRAINT_KEYWORDS:
                constraints.append(self._table_constraint(name))
            else:
                column, column_constraints = self._column_definition(name)
                columns.append(column)
                constraints.extend(column_constraints)
            if self._accept_punct(")"):
                break
            self._expect_punct(",")
        key_columns = {
            column for constraint in constraints if constraint.kind == PRIMARY_KEY for column in constraint.columns
        }
        columns = [replace(column, nullable=False) if column.name in key_columns else column for column in columns]
        return Table(name, tuple(columns), tuple(constraints))

    def _column_definition(self, table: str) -> tuple[Column, list[Constraint]]:
        name = self._identifier()
        data_type = self._data_type()
        nullable = True
        default: str | None = None
        constraints: list[Constraint] = []
        while not (self._at_punct(",") or self._at_punct(")")):
            constraint_name = self._identifier() if self._accept_keywords("CONSTRAINT") else None
            if self._accept_keywords("NOT", "NULL"):
                nullable = False
            elif self._accept_keywords("NULL"):
                nullable = True
            elif self._accept_keywords("DEFAULT"):
                default = self._default_expression()
            elif self._accept_keywords("PRIMARY", "KEY"):
                constraints.append(Constraint(constraint_name or f"pk_{table}", PRIMARY_KEY, (name,)))
            elif self._accept_keywords("UNIQUE"):
                constraints.append(Constraint(constraint_name or _auto_name("uq", table, (name,)), UNIQUE, (name,)))
            elif self._accept_keywords("REFERENCES"):
                ref_table, ref_columns = self._reference()
                constraints.append(
                    Constraint(
                        constraint_name or _auto_name("fk", table, (name,)),
                        FOREIGN_KEY,
                        (name,),
                        ref_table,
                        ref_columns,
                    )
                )
            else:
                raise self._error(f"unsupported clause in definition of column {name!r}")
        return Column(name, data_type, nullable, default), constraints

    def _data_type(self) -> str:
        words = [self._word("expected column type")]
        while self._peek_kind() == "word" and self._peek_keyword() not in _COLUMN_CLAUSE_KEYWORDS:
            words.append(self._word("expected column type"))
        base = " ".join(words).upper()
        base = _TYPE_ALIASES.get(base, base)
        if not self._accept_punct("("):
            return base
        arguments = [self._number()]
        while self._accept_punct(","):
            arguments.append(self._number())
        self._expect_punct(")")
        return f"{base}({','.join(arguments)})"

    def _default_expression(self) -> str:
        tokens: list[_Token] = []
        depth = 0
        while not self._at_end():
            token = self._tokens[self._position]
            # The first token may itself be a clause keyword, as in DEFAULT NULL.
            ends_clause = token.value in (",", ")", ";") or (tokens and token.keyword in _COLUMN_CLAUSE_KEYWORDS)
            if depth == 0 and ends_clause:
                break
            depth += {"(": 1, ")": -1}.get(token.value, 0)
            tokens.append(token)
            self._position += 1
        if not tokens or depth:
            raise self._error("malformed DEFAULT expression")
        return _render_expression(tokens)

    def _table_constraint(self, table: str) -> Constraint:
        name = self._identifier() if self._accept_keywords("CONSTRAINT") else None
        if self._accept_keywords("PRIMARY", "KEY"):
            columns = self._identifier_list()
            return Constraint(name or f"pk_{table}", PRIMARY_KEY, columns)
        if self._accept_keywords("UNIQUE"):
            columns = self._identifier_list()
            return Constraint(name or _auto_name("uq", table, columns), UNIQUE, columns)
        if self._accept_keywords("FOREIGN", "KEY"):
            columns = self._identifier_list()
            self._expect_keyword("REFERENCES")
            ref_table, ref_columns = self._reference()
            return Constraint(name or _auto_name("fk", table, columns), FOREIGN_KEY, columns, ref_table, ref_columns)
        raise self._error("unsupported table constraint")

    def _reference(self) -> tuple[str, tuple[str, ...]]:
        return self._identifier(), self._identifier_list()

    def _create_index(self, unique: bool) -> Index:
        self._accept_keywords("IF", "NOT", "EXISTS")
        name = self._identifier()
        self._expect_keyword("ON")
        table = self._identifier()
        return Index(name, table, self._identifier_list(), unique)

    def _identifier_list(self) -> tuple[str, ...]:
        self._expect_punct("(")
        names = [self._identifier()]
        while self._accept_punct(","):
            names.append(self._identifier())
        self._expect_punct(")")
        return tuple(names)

    def _identifier(self) -> str:
        token = self._next("expected identifier")
        if token.kind == "word":
            return token.value.lower()
        if token.kind == "qident":
            return token.value[1:-1].replace('""', '"')
        raise self._error("expected identifier", token)

    def _word(self, message: str) -> str:
        token = self._next(message)
        if token.kind != "word":
            raise self._error(message, token)
        return token.value

    def _number(self) -> str:
        token = self._next("expected number")
        if token.kind != "number":
            raise self._error("expected number", token)
        return token.value

    def _at_end(self) -> bool:
        return self._position >= len(self._tokens)

    def _peek_kind(self) -> str:
        return "" if self._at_end() else self._tokens[self._position].kind

    def _peek_keyword(self) -> str:
        return "" if self._at_end() else self._tokens[self._position].keyword

    def _at_punct(self, value: str) -> bool:
        return not self._at_end() and self._tokens[self._position].kind == "punct" and (
            self._tokens[self._position].value == value
        )

    def _accept_punct(self, value: str) -> bool:
        if self._at_punct(value):
            self._position += 1
            return True
        return False

    def _accept_keywords(self, *words: str) -> bool:
        window = self._tokens[self._position : self._position + len(words)]
        if [token.keyword for token in window] != list(words):
            return False
        self._position += len(words)
        return True

    def _expect_keyword(self, word: str) -> None:
        if not self._accept_keywords(word):
            raise self._error(f"expected {word}")

    def _expect_punct(self, value: str) -> None:
        if not self._accept_punct(value):
            raise self._error(f"expected {value!r}")

    def _next(self, message: str) -> _Token:
        if self._at_end():
            raise self._error(message)
        token = self._tokens[self._position]
        self._position += 1
        return token

    def _error(self, message: str, token: _Token | None = None) -> SchemaParseError:
        if token is None and not self._at_end():
            token = self._tokens[self._position]
        if token is None:
            return SchemaParseError(f"{message} at end of input")
        return SchemaParseError(f"{message} at offset {token.offset} (found {token.value!r})")
