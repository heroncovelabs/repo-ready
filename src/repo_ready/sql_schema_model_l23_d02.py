"""Structured DDL parser and normalized SQL schema model.

:func:`parse_schema` turns a DDL script made of ``CREATE TABLE`` and
``CREATE [UNIQUE] INDEX`` statements into an immutable :class:`Schema` of
:class:`Table`, :class:`Column`, :class:`Constraint` and :class:`Index`
records.  Parsing normalizes the input so that equivalent DDL yields equal
models:

- unquoted identifiers are lower-cased; quoted identifiers (``"x"``,
  ```x```, ``[x]``) keep their exact spelling;
- data types are upper-cased, whitespace-collapsed and common aliases are
  folded (``INT`` -> ``INTEGER``, ``CHARACTER VARYING(n)`` -> ``VARCHAR(n)``);
- inline column constraints (``PRIMARY KEY``, ``UNIQUE``, ``REFERENCES``,
  ``CHECK``) become table-level constraints, and unnamed constraints get
  deterministic PostgreSQL-style names (``users_pkey``, ``users_email_key``);
- primary-key columns are always ``NOT NULL``;
- a foreign key without target columns references the target's primary key.

Every parsed schema is checked by :func:`validate_schema`, which fails closed
with a :class:`SchemaValidationError` on duplicate tables, columns, indexes or
constraints, references to unknown tables/columns and invalid foreign-key
targets.  Unsupported syntax raises :class:`DDLParseError` instead of being
silently ignored.  Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

__all__ = [
    "CHECK",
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
    "normalize_type",
    "parse_schema",
    "quote_ident",
    "validate_schema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY, CHECK)


class SchemaValidationError(ValueError):
    """A schema violates a structural rule; ``code`` names the rule."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class DDLParseError(SchemaValidationError):
    """The DDL text is malformed or uses unsupported syntax."""

    def __init__(self, message: str) -> None:
        super().__init__("parse_error", message)


_PLAIN_IDENT_RE = re.compile(r"[a-z_][a-z0-9_]*")


def quote_ident(name: str) -> str:
    """Render ``name`` as SQL, double-quoting it only when required."""
    if _PLAIN_IDENT_RE.fullmatch(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def _ident_list(names: tuple[str, ...]) -> str:
    return ", ".join(quote_ident(name) for name in names)


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None

    def to_sql(self) -> str:
        parts = [quote_ident(self.name), self.data_type]
        if not self.nullable:
            parts.append("NOT NULL")
        if self.default is not None:
            parts.append(f"DEFAULT {self.default}")
        return " ".join(parts)


@dataclass(frozen=True)
class Constraint:
    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    expression: str | None = None

    def to_sql(self) -> str:
        if self.kind == PRIMARY_KEY:
            body = f"PRIMARY KEY ({_ident_list(self.columns)})"
        elif self.kind == UNIQUE:
            body = f"UNIQUE ({_ident_list(self.columns)})"
        elif self.kind == FOREIGN_KEY:
            body = (
                f"FOREIGN KEY ({_ident_list(self.columns)}) "
                f"REFERENCES {quote_ident(self.ref_table or '')} "
                f"({_ident_list(self.ref_columns)})"
            )
        else:
            body = f"CHECK ({self.expression})"
        return f"CONSTRAINT {quote_ident(self.name)} {body}"


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False

    def to_sql(self) -> str:
        unique = "UNIQUE " if self.unique else ""
        return (
            f"CREATE {unique}INDEX {quote_ident(self.name)} "
            f"ON {quote_ident(self.table)} ({_ident_list(self.columns)});"
        )


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        return next((col for col in self.columns if col.name == name), None)

    def constraint(self, name: str) -> Constraint | None:
        return next((con for con in self.constraints if con.name == name), None)


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)

    def index(self, name: str) -> Index | None:
        return next((index for index in self.indexes if index.name == name), None)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def validate_schema(schema: Schema) -> Schema:
    """Return ``schema`` unchanged or raise :class:`SchemaValidationError`."""
    tables: dict[str, Table] = {}
    for table in schema.tables:
        if table.name in tables:
            raise SchemaValidationError(
                "duplicate_table", f"table {table.name!r} is defined more than once"
            )
        tables[table.name] = table
        _validate_table(table)

    index_names: set[str] = set()
    for index in schema.indexes:
        if index.name in index_names:
            raise SchemaValidationError(
                "duplicate_index", f"index {index.name!r} is defined more than once"
            )
        index_names.add(index.name)
        table = tables.get(index.table)
        if table is None:
            raise SchemaValidationError(
                "unknown_table",
                f"index {index.name!r} is on unknown table {index.table!r}",
            )
        _require_columns(table, index.columns, f"index {index.name!r}")

    for table in schema.tables:
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                _validate_foreign_key(table, constraint, tables, schema.indexes)
    return schema


def _validate_table(table: Table) -> None:
    if not table.columns:
        raise SchemaValidationError(
            "empty_table", f"table {table.name!r} has no columns"
        )
    seen: set[str] = set()
    for column in table.columns:
        if column.name in seen:
            raise SchemaValidationError(
                "duplicate_column",
                f"column {column.name!r} is defined more than once "
                f"in table {table.name!r}",
            )
        seen.add(column.name)

    names: set[str] = set()
    primary_keys = 0
    for constraint in table.constraints:
        label = f"constraint {constraint.name!r} on table {table.name!r}"
        if constraint.name in names:
            raise SchemaValidationError(
                "duplicate_constraint", f"{label} is defined more than once"
            )
        names.add(constraint.name)
        if constraint.kind not in CONSTRAINT_KINDS:
            raise SchemaValidationError(
                "unknown_constraint_kind", f"{label} has kind {constraint.kind!r}"
            )
        if constraint.kind == PRIMARY_KEY:
            primary_keys += 1
            if primary_keys > 1:
                raise SchemaValidationError(
                    "multiple_primary_keys",
                    f"table {table.name!r} declares more than one primary key",
                )
        if constraint.kind != CHECK and not constraint.columns:
            raise SchemaValidationError("unknown_column", f"{label} has no columns")
        _require_columns(table, constraint.columns, label)


def _require_columns(table: Table, columns: tuple[str, ...], label: str) -> None:
    for name in columns:
        if table.column(name) is None:
            raise SchemaValidationError(
                "unknown_column",
                f"{label} references unknown column {name!r} "
                f"in table {table.name!r}",
            )


def _validate_foreign_key(
    table: Table,
    constraint: Constraint,
    tables: dict[str, Table],
    indexes: tuple[Index, ...],
) -> None:
    label = f"foreign key {constraint.name!r} on table {table.name!r}"
    target = tables.get(constraint.ref_table or "")
    if target is None:
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"{label} references unknown table {constraint.ref_table!r}",
        )
    if not constraint.ref_columns:
        raise SchemaValidationError(
            "invalid_foreign_key", f"{label} has no referenced columns"
        )
    if len(constraint.ref_columns) != len(constraint.columns):
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"{label} maps {len(constraint.columns)} column(s) "
            f"to {len(constraint.ref_columns)} referenced column(s)",
        )
    for name in constraint.ref_columns:
        if target.column(name) is None:
            raise SchemaValidationError(
                "invalid_foreign_key",
                f"{label} references unknown column {name!r} "
                f"in table {target.name!r}",
            )
    unique_keys = {
        frozenset(con.columns)
        for con in target.constraints
        if con.kind in (PRIMARY_KEY, UNIQUE)
    }
    unique_keys.update(
        frozenset(index.columns)
        for index in indexes
        if index.unique and index.table == target.name
    )
    if frozenset(constraint.ref_columns) not in unique_keys:
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"{label} references ({', '.join(constraint.ref_columns)}) "
            f"which is not a primary key or unique key of {target.name!r}",
        )


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    |(?P<string>'(?:[^']|'')*')
    |(?P<ident>"(?:[^"]|"")+"|`[^`]+`|\[[^\]]+\])
    |(?P<number>\d+(?:\.\d+)?)
    |(?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    |(?P<punct>[(),;])
    |(?P<op><>|<=|>=|!=|\|\||::|[-+*/%=<>])
    """,
    re.VERBOSE | re.DOTALL,
)

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "CHARACTER VARYING": "VARCHAR",
    "DECIMAL": "NUMERIC",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
}

_COLUMN_CLAUSE_KEYWORDS = frozenset(
    {"CONSTRAINT", "NOT", "NULL", "PRIMARY", "UNIQUE", "DEFAULT", "REFERENCES", "CHECK"}
)
_TABLE_CONSTRAINT_KEYWORDS = frozenset(
    {"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"}
)
_EXPRESSION_KEYWORDS = frozenset(
    {
        "AND", "BETWEEN", "CURRENT_DATE", "CURRENT_TIME", "CURRENT_TIMESTAMP",
        "FALSE", "IN", "IS", "LIKE", "NOT", "NULL", "OR", "TRUE",
    }
)


def normalize_type(data_type: str) -> str:
    """Upper-case ``data_type``, collapse whitespace and fold aliases."""
    text = re.sub(r"\s+", " ", data_type.strip().upper())
    text = re.sub(r"\s*\(\s*", "(", text)
    text = re.sub(r"\s*,\s*", ",", text)
    text = re.sub(r"\s*\)", ")", text)
    for alias, canonical in _TYPE_ALIASES.items():
        if text == alias or text.startswith(alias + "(") or text.startswith(alias + " "):
            return canonical + text[len(alias):]
    return text


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    pos: int

    @property
    def keyword(self) -> str:
        return self.text.upper() if self.kind == "word" else ""


def _tokenize(ddl: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(ddl):
        match = _TOKEN_RE.match(ddl, pos)
        if match is None:
            raise DDLParseError(f"unexpected character {ddl[pos]!r} at offset {pos}")
        kind = match.lastgroup or ""
        text = match.group()
        if kind == "ident":
            inner = text[1:-1]
            text = inner.replace('""', '"') if text[0] == '"' else inner
        if kind != "space":
            tokens.append(_Token(kind, text, pos))
        pos = match.end()
    return tokens


def _render_expression(tokens: list[_Token]) -> str:
    out = ""
    prev: _Token | None = None
    for token in tokens:
        if token.kind == "word":
            word = token.text.upper()
            text = word if word in _EXPRESSION_KEYWORDS else token.text.lower()
        elif token.kind == "ident":
            text = quote_ident(token.text)
        else:
            text = token.text
        glued = prev is None or prev.text == "(" or text in (")", ",")
        if text == "(" and prev is not None and prev.kind in ("word", "ident"):
            glued = True
        out += text if glued else " " + text
        prev = token
    return out


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> _Token | None:
        index = self.pos + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def advance(self) -> _Token:
        token = self.peek()
        if token is None:
            raise DDLParseError("unexpected end of input")
        self.pos += 1
        return token

    def fail(self, expected: str) -> DDLParseError:
        token = self.peek()
        if token is None:
            return DDLParseError(f"expected {expected} but input ended")
        return DDLParseError(
            f"expected {expected} but found {token.text!r} at offset {token.pos}"
        )

    def at_punct(self, char: str) -> bool:
        token = self.peek()
        return token is not None and token.kind == "punct" and token.text == char

    def accept_punct(self, char: str) -> bool:
        if self.at_punct(char):
            self.pos += 1
            return True
        return False

    def expect_punct(self, char: str) -> None:
        if not self.accept_punct(char):
            raise self.fail(repr(char))

    def accept_keywords(self, *words: str) -> bool:
        for offset, word in enumerate(words):
            token = self.peek(offset)
            if token is None or token.keyword != word:
                return False
        self.pos += len(words)
        return True

    def expect_keywords(self, *words: str) -> None:
        if not self.accept_keywords(*words):
            raise self.fail(" ".join(words))

    def identifier(self) -> str:
        token = self.peek()
        if token is None or token.kind not in ("word", "ident"):
            raise self.fail("identifier")
        self.pos += 1
        return token.text.lower() if token.kind == "word" else token.text

    def identifier_list(self) -> tuple[str, ...]:
        self.expect_punct("(")
        names = [self.identifier()]
        while self.accept_punct(","):
            names.append(self.identifier())
        self.expect_punct(")")
        return tuple(names)

    def group_tokens(self) -> list[_Token]:
        """Consume a balanced ``( ... )`` group and return the inner tokens."""
        self.expect_punct("(")
        depth = 1
        inner: list[_Token] = []
        while True:
            token = self.advance()
            if token.kind == "punct" and token.text == "(":
                depth += 1
            elif token.kind == "punct" and token.text == ")":
                depth -= 1
                if depth == 0:
                    return inner
            elif token.kind == "punct" and token.text == ";":
                raise DDLParseError(f"unbalanced parentheses at offset {token.pos}")
            inner.append(token)

    def expression_term(self) -> str:
        token = self.peek()
        if token is None:
            raise self.fail("expression")
        if self.at_punct("("):
            return "(" + _render_expression(self.group_tokens()) + ")"
        if token.kind == "op" and token.text in "+-":
            following = self.peek(1)
            if following is not None and following.kind == "number":
                self.pos += 2
                return token.text + following.text
        if token.kind in ("word", "ident"):
            following = self.peek(1)
            if following is not None and following.kind == "punct" and following.text == "(":
                self.pos += 1
                call = _render_expression([token])
                return call + "(" + _render_expression(self.group_tokens()) + ")"
        if token.kind in ("word", "ident", "string", "number"):
            self.pos += 1
            return _render_expression([token])
        raise self.fail("expression")


@dataclass
class _PendingConstraint:
    name: str | None
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    expression: str | None = None


def parse_schema(ddl: str) -> Schema:
    """Parse ``ddl`` into a normalized, validated :class:`Schema`."""
    parser = _Parser(_tokenize(ddl))
    tables: list[Table] = []
    indexes: list[Index] = []
    while True:
        while parser.accept_punct(";"):
            pass
        if parser.peek() is None:
            break
        parser.expect_keywords("CREATE")
        if parser.accept_keywords("TABLE"):
            tables.append(_parse_create_table(parser))
        elif parser.accept_keywords("UNIQUE", "INDEX"):
            indexes.append(_parse_create_index(parser, unique=True))
        elif parser.accept_keywords("INDEX"):
            indexes.append(_parse_create_index(parser, unique=False))
        else:
            raise parser.fail("TABLE, INDEX or UNIQUE INDEX")
        if parser.peek() is not None:
            parser.expect_punct(";")

    primary_keys = {
        table.name: con.columns
        for table in tables
        for con in table.constraints
        if con.kind == PRIMARY_KEY
    }
    resolved = tuple(_resolve_foreign_keys(table, primary_keys) for table in tables)
    return validate_schema(Schema(tables=resolved, indexes=tuple(indexes)))


def _resolve_foreign_keys(
    table: Table, primary_keys: dict[str, tuple[str, ...]]
) -> Table:
    constraints = tuple(
        replace(con, ref_columns=primary_keys.get(con.ref_table or "", ()))
        if con.kind == FOREIGN_KEY and not con.ref_columns
        else con
        for con in table.constraints
    )
    return replace(table, constraints=constraints)


def _parse_create_index(parser: _Parser, *, unique: bool) -> Index:
    parser.accept_keywords("IF", "NOT", "EXISTS")
    name = parser.identifier()
    parser.expect_keywords("ON")
    table = parser.identifier()
    return Index(name=name, table=table, columns=parser.identifier_list(), unique=unique)


def _parse_create_table(parser: _Parser) -> Table:
    parser.accept_keywords("IF", "NOT", "EXISTS")
    name = parser.identifier()
    columns: list[Column] = []
    pending: list[_PendingConstraint] = []
    parser.expect_punct("(")
    while True:
        token = parser.peek()
        if token is not None and token.keyword in _TABLE_CONSTRAINT_KEYWORDS:
            pending.append(_parse_table_constraint(parser))
        else:
            columns.append(_parse_column(parser, pending))
        if not parser.accept_punct(","):
            break
    parser.expect_punct(")")

    constraints = _name_constraints(name, pending)
    pk_columns = {
        col for con in constraints if con.kind == PRIMARY_KEY for col in con.columns
    }
    columns = [
        replace(col, nullable=False) if col.name in pk_columns else col
        for col in columns
    ]
    return Table(name=name, columns=tuple(columns), constraints=constraints)


def _parse_column(parser: _Parser, pending: list[_PendingConstraint]) -> Column:
    name = parser.identifier()
    data_type = _parse_type(parser)
    nullable = True
    default: str | None = None
    constraint_name: str | None = None
    while not (parser.at_punct(",") or parser.at_punct(")")):
        if parser.accept_keywords("CONSTRAINT"):
            constraint_name = parser.identifier()
            continue
        if parser.accept_keywords("NOT", "NULL"):
            nullable = False
        elif parser.accept_keywords("NULL"):
            nullable = True
        elif parser.accept_keywords("DEFAULT"):
            default = parser.expression_term()
        elif parser.accept_keywords("PRIMARY", "KEY"):
            pending.append(_PendingConstraint(constraint_name, PRIMARY_KEY, (name,)))
        elif parser.accept_keywords("UNIQUE"):
            pending.append(_PendingConstraint(constraint_name, UNIQUE, (name,)))
        elif parser.accept_keywords("REFERENCES"):
            ref_table = parser.identifier()
            ref_columns = parser.identifier_list() if parser.at_punct("(") else ()
            pending.append(
                _PendingConstraint(
                    constraint_name, FOREIGN_KEY, (name,), ref_table, ref_columns
                )
            )
        elif parser.accept_keywords("CHECK"):
            expression = _render_expression(parser.group_tokens())
            pending.append(
                _PendingConstraint(constraint_name, CHECK, (name,), expression=expression)
            )
        else:
            raise parser.fail(f"column clause for {name!r}")
        constraint_name = None
    return Column(name=name, data_type=data_type, nullable=nullable, default=default)


def _parse_type(parser: _Parser) -> str:
    parts: list[str] = []
    while True:
        token = parser.peek()
        if token is None or token.kind != "word" or token.keyword in _COLUMN_CLAUSE_KEYWORDS:
            break
        parser.advance()
        parts.append(token.keyword)
        if parser.at_punct("("):
            args = parser.group_tokens()
            if not args or any(
                arg.kind != "number" and arg.text != "," for arg in args
            ):
                raise DDLParseError(
                    f"invalid arguments for type {token.keyword!r} at offset {token.pos}"
                )
            parts[-1] += "(" + "".join(arg.text for arg in args) + ")"
    if not parts:
        raise parser.fail("data type")
    return normalize_type(" ".join(parts))


def _parse_table_constraint(parser: _Parser) -> _PendingConstraint:
    name = parser.identifier() if parser.accept_keywords("CONSTRAINT") else None
    if parser.accept_keywords("PRIMARY", "KEY"):
        return _PendingConstraint(name, PRIMARY_KEY, parser.identifier_list())
    if parser.accept_keywords("UNIQUE"):
        return _PendingConstraint(name, UNIQUE, parser.identifier_list())
    if parser.accept_keywords("FOREIGN", "KEY"):
        columns = parser.identifier_list()
        parser.expect_keywords("REFERENCES")
        ref_table = parser.identifier()
        ref_columns = parser.identifier_list() if parser.at_punct("(") else ()
        return _PendingConstraint(name, FOREIGN_KEY, columns, ref_table, ref_columns)
    if parser.accept_keywords("CHECK"):
        expression = _render_expression(parser.group_tokens())
        return _PendingConstraint(name, CHECK, expression=expression)
    raise parser.fail("PRIMARY KEY, UNIQUE, FOREIGN KEY or CHECK")


def _name_constraints(
    table: str, pending: list[_PendingConstraint]
) -> tuple[Constraint, ...]:
    """Give unnamed constraints deterministic PostgreSQL-style names."""
    taken = {item.name for item in pending if item.name is not None}
    suffixes = {PRIMARY_KEY: "pkey", UNIQUE: "key", FOREIGN_KEY: "fkey", CHECK: "check"}
    constraints: list[Constraint] = []
    for item in pending:
        name = item.name
        if name is None:
            if item.kind == PRIMARY_KEY:
                base = f"{table}_pkey"
            else:
                base = "_".join((table, *item.columns, suffixes[item.kind]))
            name, counter = base, 0
            while name in taken:
                counter += 1
                name = f"{base}{counter}"
            taken.add(name)
        constraints.append(
            Constraint(
                name=name,
                kind=item.kind,
                columns=item.columns,
                ref_table=item.ref_table,
                ref_columns=item.ref_columns,
                expression=item.expression,
            )
        )
    return tuple(constraints)
