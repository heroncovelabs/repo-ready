"""Structured DDL parser and normalized SQL schema model.

:func:`parse_schema` reads a PostgreSQL-flavoured subset of DDL —
``CREATE TABLE`` and ``CREATE [UNIQUE] INDEX`` statements — into frozen
dataclasses (:class:`Schema`, :class:`Table`, :class:`Column`,
:class:`Constraint`, :class:`Index`).  Any other statement, or any clause the
parser does not understand, raises :class:`SchemaValidationError` instead of
being silently skipped.

Normalization rules, so equivalent DDL yields equal models:

- unquoted identifiers are lower-cased; quoted ones (``"X"``, ```X```,
  ``[X]``) keep their exact spelling;
- type names are upper-cased, whitespace is collapsed and common aliases are
  folded (``int`` -> ``INTEGER``, ``varchar( 255 )`` -> ``VARCHAR(255)``);
- column-level ``PRIMARY KEY`` / ``UNIQUE`` / ``REFERENCES`` / ``CHECK``
  clauses become table constraints, primary-key columns become ``NOT NULL``
  and unnamed constraints get deterministic Postgres-style names;
- a foreign key without referenced columns targets the referenced table's
  primary key;
- tables, indexes and constraints are sorted by name; columns keep their
  declaration order.

Every :class:`Schema` is validated on construction: duplicate table, column,
index or constraint names, references to unknown tables or columns, and
foreign keys whose target is missing or not a primary/unique key all raise
:class:`SchemaValidationError` with a machine-readable ``code``.  Only the
Python standard library is used.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace

__all__ = [
    "CHECK",
    "CONSTRAINT_KINDS",
    "FOREIGN_KEY",
    "PRIMARY_KEY",
    "UNIQUE",
    "Column",
    "Constraint",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "parse_schema",
    "quote_ident",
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

SYNTAX_ERROR = "syntax_error"
UNSUPPORTED_STATEMENT = "unsupported_statement"
DUPLICATE_TABLE = "duplicate_table"
DUPLICATE_COLUMN = "duplicate_column"
DUPLICATE_INDEX = "duplicate_index"
DUPLICATE_CONSTRAINT = "duplicate_constraint"
UNKNOWN_TABLE = "unknown_table"
UNKNOWN_COLUMN = "unknown_column"
INVALID_FOREIGN_KEY = "invalid_foreign_key"

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT2": "SMALLINT",
    "INT4": "INTEGER",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "DECIMAL": "NUMERIC",
    "FLOAT": "DOUBLE PRECISION",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "CHARACTER": "CHAR",
    "CHARACTER VARYING": "VARCHAR",
    "TIMESTAMP WITHOUT TIME ZONE": "TIMESTAMP",
    "TIMESTAMP WITH TIME ZONE": "TIMESTAMPTZ",
}
# Words that end a column type; they may not be used as bare identifiers.
_COLUMN_KEYWORDS = frozenset(
    {"CHECK", "COLLATE", "CONSTRAINT", "DEFAULT", "GENERATED", "NOT", "NULL",
     "PRIMARY", "REFERENCES", "UNIQUE"}
)
_TABLE_CONSTRAINT_STARTS = ("CHECK", "CONSTRAINT", "FOREIGN", "PRIMARY", "UNIQUE")
_RESERVED = _COLUMN_KEYWORDS | {"FOREIGN", "ON"}
_REFERENTIAL_ACTIONS = (
    ("CASCADE",), ("RESTRICT",), ("NO", "ACTION"), ("SET", "NULL"), ("SET", "DEFAULT"),
)
_PLAIN_IDENT_RE = re.compile(r"[a-z_][a-z0-9_$]*")
_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    |(?P<string>'(?:[^']|'')*')
    |(?P<ident>"(?:[^"]|"")+"|`[^`]+`|\[[^\]]+\])
    |(?P<number>\d+(?:\.\d+)?)
    |(?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    |(?P<punct>::|<>|<=|>=|!=|\|\||[(),;.=<>+\-*/%])
    """,
    re.VERBOSE | re.DOTALL,
)


class SchemaValidationError(ValueError):
    """DDL that cannot be parsed or describes an inconsistent schema."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class Constraint:
    """A table constraint; ``kind`` is one of :data:`CONSTRAINT_KINDS`."""

    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    expression: str | None = None
    on_delete: str | None = None
    on_update: str | None = None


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
    constraints: tuple[Constraint, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "constraints", tuple(sorted(self.constraints, key=lambda c: c.name))
        )

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    @property
    def primary_key(self) -> Constraint | None:
        return next((c for c in self.constraints if c.kind == PRIMARY_KEY), None)


@dataclass(frozen=True)
class Schema:
    """A validated set of tables and (schema-wide, uniquely named) indexes."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "tables", tuple(sorted(self.tables, key=lambda t: t.name)))
        object.__setattr__(self, "indexes", tuple(sorted(self.indexes, key=lambda i: i.name)))
        _validate(self)

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)


# --- validation -------------------------------------------------------------


def _reject_duplicates(names: Iterable[str], code: str, what: str) -> None:
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        raise SchemaValidationError(code, f"duplicate {what} {duplicates[0]!r}")


def _require_columns(table: Table, columns: Iterable[str], owner: str) -> None:
    for column in columns:
        if table.column(column) is None:
            raise SchemaValidationError(
                UNKNOWN_COLUMN, f"{owner} references unknown column {table.name}.{column}"
            )


def _validate(schema: Schema) -> None:
    _reject_duplicates((t.name for t in schema.tables), DUPLICATE_TABLE, "table")
    for table in schema.tables:
        _reject_duplicates(
            (c.name for c in table.columns), DUPLICATE_COLUMN, f"column in table {table.name!r}:"
        )
        _reject_duplicates(
            (c.name for c in table.constraints),
            DUPLICATE_CONSTRAINT,
            f"constraint in table {table.name!r}:",
        )
        if sum(c.kind == PRIMARY_KEY for c in table.constraints) > 1:
            raise SchemaValidationError(
                DUPLICATE_CONSTRAINT, f"table {table.name!r} declares more than one primary key"
            )
        for constraint in table.constraints:
            _require_columns(table, constraint.columns, f"constraint {constraint.name!r}")

    _reject_duplicates((i.name for i in schema.indexes), DUPLICATE_INDEX, "index")
    for index in schema.indexes:
        table = schema.table(index.table)
        if table is None:
            raise SchemaValidationError(
                UNKNOWN_TABLE, f"index {index.name!r} references unknown table {index.table!r}"
            )
        _require_columns(table, index.columns, f"index {index.name!r}")

    for table in schema.tables:
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                _validate_foreign_key(schema, table, constraint)


def _validate_foreign_key(schema: Schema, table: Table, fk: Constraint) -> None:
    def fail(problem: str) -> SchemaValidationError:
        return SchemaValidationError(
            INVALID_FOREIGN_KEY, f"foreign key {table.name}.{fk.name} {problem}"
        )

    target = schema.table(fk.ref_table or "")
    if target is None:
        raise fail(f"references unknown table {fk.ref_table!r}")
    if not fk.ref_columns:
        raise fail(f"has no referenced columns and {target.name!r} has no primary key")
    missing = [c for c in fk.ref_columns if target.column(c) is None]
    if missing:
        raise fail(f"references unknown column {target.name}.{missing[0]}")
    if len(fk.ref_columns) != len(fk.columns):
        raise fail(f"maps {len(fk.columns)} column(s) onto {len(fk.ref_columns)}")
    unique_keys = {frozenset(c.columns) for c in target.constraints if c.kind in (PRIMARY_KEY, UNIQUE)}
    unique_keys.update(
        frozenset(i.columns) for i in schema.indexes if i.unique and i.table == target.name
    )
    if frozenset(fk.ref_columns) not in unique_keys:
        raise fail(
            f"targets {target.name}({', '.join(fk.ref_columns)}), "
            "which is not a primary key or unique key"
        )


# --- rendering --------------------------------------------------------------


def quote_ident(name: str) -> str:
    """Return ``name`` bare when it re-parses to itself, double-quoted otherwise."""
    if _PLAIN_IDENT_RE.fullmatch(name) and name.upper() not in _RESERVED:
        return name
    return '"' + name.replace('"', '""') + '"'


def _ident_list(names: Iterable[str]) -> str:
    return ", ".join(quote_ident(name) for name in names)


def render_column(column: Column) -> str:
    parts = [quote_ident(column.name), column.data_type]
    if not column.nullable:
        parts.append("NOT NULL")
    if column.default is not None:
        parts.append(f"DEFAULT {column.default}")
    return " ".join(parts)


def render_constraint(constraint: Constraint) -> str:
    columns = _ident_list(constraint.columns)
    if constraint.kind == PRIMARY_KEY:
        body = f"PRIMARY KEY ({columns})"
    elif constraint.kind == UNIQUE:
        body = f"UNIQUE ({columns})"
    elif constraint.kind == CHECK:
        body = f"CHECK ({constraint.expression})"
    else:
        body = (
            f"FOREIGN KEY ({columns}) REFERENCES {quote_ident(constraint.ref_table or '')}"
            f" ({_ident_list(constraint.ref_columns)})"
        )
        if constraint.on_delete:
            body += f" ON DELETE {constraint.on_delete}"
        if constraint.on_update:
            body += f" ON UPDATE {constraint.on_update}"
    return f"CONSTRAINT {quote_ident(constraint.name)} {body}"


def render_create_table(table: Table, *, include_foreign_keys: bool = True) -> str:
    elements = [render_column(column) for column in table.columns]
    elements.extend(
        render_constraint(constraint)
        for constraint in table.constraints
        if include_foreign_keys or constraint.kind != FOREIGN_KEY
    )
    return f"CREATE TABLE {quote_ident(table.name)} ({', '.join(elements)})"


def render_create_index(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return (
        f"CREATE {unique}INDEX {quote_ident(index.name)} ON {quote_ident(index.table)}"
        f" ({_ident_list(index.columns)})"
    )


# --- parsing ----------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str


def _tokenize(ddl: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(ddl):
        match = _TOKEN_RE.match(ddl, pos)
        if match is None:
            raise SchemaValidationError(
                SYNTAX_ERROR, f"unexpected character {ddl[pos]!r} at offset {pos}"
            )
        if match.lastgroup != "space":
            tokens.append(_Token(match.lastgroup or "", match.group()))
        pos = match.end()
    return tokens


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = [[]]
    for token in tokens:
        if token.kind == "punct" and token.text == ";":
            statements.append([])
        else:
            statements[-1].append(token)
    return [statement for statement in statements if statement]


def _is_glued(previous: _Token, token: _Token) -> bool:
    if token.kind == "punct" and token.text in (")", ",", "::", "."):
        return True
    if previous.kind == "punct" and previous.text in ("(", "::", "."):
        return True
    return token.text == "(" and previous.kind in ("word", "ident")


def _render_tokens(tokens: list[_Token]) -> str:
    """Join expression tokens with canonical spacing and lower-cased words."""
    parts: list[str] = []
    for position, token in enumerate(tokens):
        if position and not _is_glued(tokens[position - 1], token):
            parts.append(" ")
        parts.append(token.text.lower() if token.kind == "word" else token.text)
    return "".join(parts)


def _normalize_type(words: list[str], args: list[str]) -> str:
    base = " ".join(words)
    base = _TYPE_ALIASES.get(base, base)
    return f"{base}({','.join(args)})" if args else base


class _Parser:
    """Recursive-descent parser over the tokens of one statement."""

    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self, offset: int = 0) -> _Token | None:
        index = self._pos + offset
        return self._tokens[index] if index < len(self._tokens) else None

    def _error(self, expected: str) -> SchemaValidationError:
        token = self._peek()
        found = repr(token.text) if token else "end of statement"
        return SchemaValidationError(SYNTAX_ERROR, f"expected {expected}, found {found}")

    def _next(self) -> _Token:
        token = self._peek()
        if token is None:
            raise self._error("more input")
        self._pos += 1
        return token

    def _peek_word(self, *words: str) -> bool:
        token = self._peek()
        return token is not None and token.kind == "word" and token.text.upper() in words

    def _peek_punct(self, *puncts: str) -> bool:
        token = self._peek()
        return token is not None and token.kind == "punct" and token.text in puncts

    def accept(self, *words: str) -> bool:
        """Consume the keyword sequence ``words`` if it comes next."""
        for offset, word in enumerate(words):
            token = self._peek(offset)
            if token is None or token.kind != "word" or token.text.upper() != word:
                return False
        self._pos += len(words)
        return True

    def expect(self, *words: str) -> None:
        if not self.accept(*words):
            raise self._error(" ".join(words))

    def _accept_punct(self, punct: str) -> bool:
        if self._peek_punct(punct):
            self._pos += 1
            return True
        return False

    def _expect_punct(self, punct: str) -> None:
        if not self._accept_punct(punct):
            raise self._error(repr(punct))

    def expect_end(self) -> None:
        if self._peek() is not None:
            raise self._error("end of statement")

    def _identifier(self) -> str:
        token = self._peek()
        if token is not None and token.kind == "word" and token.text.upper() not in _RESERVED:
            self._pos += 1
            return token.text.lower()
        if token is not None and token.kind == "ident":
            self._pos += 1
            if token.text[0] == '"':
                return token.text[1:-1].replace('""', '"')
            return token.text[1:-1]
        raise self._error("an identifier")

    def _identifier_list(self) -> tuple[str, ...]:
        self._expect_punct("(")
        names = [self._identifier()]
        while self._accept_punct(","):
            names.append(self._identifier())
        self._expect_punct(")")
        return tuple(names)

    def _balanced_group(self) -> list[_Token]:
        self._expect_punct("(")
        tokens = [_Token("punct", "(")]
        depth = 1
        while depth:
            token = self._next()
            if token.kind == "punct" and token.text in "()":
                depth += 1 if token.text == "(" else -1
            tokens.append(token)
        return tokens

    def _atom(self) -> list[_Token]:
        if self._peek_punct("("):
            return self._balanced_group()
        token = self._next()
        if token.kind == "punct" and token.text in ("-", "+"):
            return [token, *self._atom()]
        if token.kind == "punct" or token.text.upper() in _RESERVED - {"NULL"}:
            raise SchemaValidationError(SYNTAX_ERROR, f"unexpected {token.text!r} in expression")
        tokens = [token]
        if token.kind == "word" and self._peek_punct("("):
            tokens.extend(self._balanced_group())
        return tokens

    def _default_expression(self) -> str:
        tokens = self._atom()
        while self._peek_punct("::"):
            tokens.append(self._next())
            tokens.extend(self._atom())
        return _render_tokens(tokens)

    def _check_expression(self) -> str:
        return _render_tokens(self._balanced_group()[1:-1])

    def _data_type(self) -> str:
        words: list[str] = []
        args: list[str] = []
        while True:
            token = self._peek()
            if token and token.kind == "word" and token.text.upper() not in _COLUMN_KEYWORDS:
                words.append(token.text.upper())
                self._pos += 1
            elif words and not args and self._accept_punct("("):
                args.append(self._next_number())
                while self._accept_punct(","):
                    args.append(self._next_number())
                self._expect_punct(")")
            else:
                break
        if not words:
            raise self._error("a column type")
        return _normalize_type(words, args)

    def _next_number(self) -> str:
        token = self._peek()
        if token is None or token.kind != "number":
            raise self._error("a numeric type argument")
        self._pos += 1
        return token.text

    def _referential_action(self) -> str:
        for words in _REFERENTIAL_ACTIONS:
            if self.accept(*words):
                return " ".join(words)
        raise self._error("a referential action")

    def _references(self, name: str, columns: tuple[str, ...]) -> Constraint:
        ref_table = self._identifier()
        ref_columns = self._identifier_list() if self._peek_punct("(") else ()
        actions: dict[str, str] = {}
        while self.accept("ON"):
            event = "on_delete" if self.accept("DELETE") else None
            if event is None:
                self.expect("UPDATE")
                event = "on_update"
            actions[event] = self._referential_action()
        return Constraint(name, FOREIGN_KEY, columns, ref_table, ref_columns, **actions)

    def _column_definition(self) -> tuple[Column, list[Constraint]]:
        name = self._identifier()
        data_type = self._data_type()
        nullable, default = True, None
        constraints: list[Constraint] = []
        while not self._peek_punct(",", ")"):
            constraint_name = self._identifier() if self.accept("CONSTRAINT") else ""
            if self.accept("NOT", "NULL"):
                nullable = False
            elif self.accept("NULL"):
                nullable = True
            elif self.accept("DEFAULT"):
                default = self._default_expression()
            elif self.accept("PRIMARY", "KEY"):
                constraints.append(Constraint(constraint_name, PRIMARY_KEY, (name,)))
            elif self.accept("UNIQUE"):
                constraints.append(Constraint(constraint_name, UNIQUE, (name,)))
            elif self.accept("REFERENCES"):
                constraints.append(self._references(constraint_name, (name,)))
            elif self.accept("CHECK"):
                constraints.append(
                    Constraint(constraint_name, CHECK, expression=self._check_expression())
                )
            else:
                raise self._error(f"a column constraint for {name!r}")
        return Column(name, data_type, nullable, default), constraints

    def _table_constraint(self) -> Constraint:
        name = self._identifier() if self.accept("CONSTRAINT") else ""
        if self.accept("PRIMARY", "KEY"):
            return Constraint(name, PRIMARY_KEY, self._identifier_list())
        if self.accept("UNIQUE"):
            return Constraint(name, UNIQUE, self._identifier_list())
        if self.accept("FOREIGN", "KEY"):
            columns = self._identifier_list()
            self.expect("REFERENCES")
            return self._references(name, columns)
        self.expect("CHECK")
        return Constraint(name, CHECK, expression=self._check_expression())

    def create_table(self) -> Table:
        self.accept("IF", "NOT", "EXISTS")
        name = self._identifier()
        self._expect_punct("(")
        columns: list[Column] = []
        constraints: list[Constraint] = []
        while True:
            if self._peek_word(*_TABLE_CONSTRAINT_STARTS):
                constraints.append(self._table_constraint())
            else:
                column, inline = self._column_definition()
                columns.append(column)
                constraints.extend(inline)
            if self._accept_punct(")"):
                break
            self._expect_punct(",")
        key_columns = {c for con in constraints if con.kind == PRIMARY_KEY for c in con.columns}
        columns = [replace(c, nullable=False) if c.name in key_columns else c for c in columns]
        return Table(name, tuple(columns), _name_constraints(name, constraints))

    def create_index(self, unique: bool) -> Index:
        self.accept("IF", "NOT", "EXISTS")
        name = self._identifier()
        self.expect("ON")
        table = self._identifier()
        return Index(name, table, self._identifier_list(), unique)


def _default_constraint_name(table: str, constraint: Constraint) -> str:
    columns = "_".join(constraint.columns)
    return {
        PRIMARY_KEY: f"{table}_pkey",
        UNIQUE: f"{table}_{columns}_key",
        FOREIGN_KEY: f"{table}_{columns}_fkey",
        CHECK: f"{table}_check",
    }[constraint.kind]


def _name_constraints(table: str, constraints: list[Constraint]) -> tuple[Constraint, ...]:
    """Give unnamed constraints a default name that does not clash with any other."""
    used = {constraint.name for constraint in constraints if constraint.name}
    named = []
    for constraint in constraints:
        if not constraint.name:
            base = _default_constraint_name(table, constraint)
            name, suffix = base, 0
            while name in used:
                suffix += 1
                name = f"{base}{suffix}"
            used.add(name)
            constraint = replace(constraint, name=name)
        named.append(constraint)
    return tuple(named)


def _resolve_foreign_keys(tables: list[Table]) -> list[Table]:
    """Point foreign keys without referenced columns at the target's primary key."""
    primary_keys = {}
    for table in tables:
        if table.primary_key is not None:
            primary_keys.setdefault(table.name, table.primary_key.columns)
    resolved = []
    for table in tables:
        constraints = tuple(
            replace(c, ref_columns=primary_keys.get(c.ref_table or "", ()))
            if c.kind == FOREIGN_KEY and not c.ref_columns
            else c
            for c in table.constraints
        )
        resolved.append(replace(table, constraints=constraints))
    return resolved


def parse_schema(ddl: str) -> Schema:
    """Parse ``CREATE TABLE`` / ``CREATE INDEX`` DDL into a validated :class:`Schema`."""
    tables: list[Table] = []
    indexes: list[Index] = []
    for statement in _split_statements(_tokenize(ddl)):
        parser = _Parser(statement)
        if parser.accept("CREATE", "TABLE"):
            tables.append(parser.create_table())
        elif parser.accept("CREATE", "INDEX"):
            indexes.append(parser.create_index(unique=False))
        elif parser.accept("CREATE", "UNIQUE", "INDEX"):
            indexes.append(parser.create_index(unique=True))
        else:
            leading = " ".join(token.text.upper() for token in statement[:3])
            raise SchemaValidationError(
                UNSUPPORTED_STATEMENT,
                f"only CREATE TABLE and CREATE [UNIQUE] INDEX are supported, got {leading!r}",
            )
        parser.expect_end()
    return Schema(tuple(_resolve_foreign_keys(tables)), tuple(indexes))
