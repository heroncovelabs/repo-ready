"""Structured DDL parser and normalized SQL schema model.

:func:`parse_schema` turns a string of ``CREATE TABLE`` / ``CREATE [UNIQUE]
INDEX`` statements into an immutable :class:`Schema` of :class:`Table`,
:class:`Column`, :class:`Constraint` and :class:`Index` records.  Parsing is
token based (``--`` and ``/* */`` comments are ignored) and normalizes the
input so that equivalent definitions compare equal:

- identifiers are lower-cased and unquoted (rendered quoted only when needed);
- types are upper-cased with aliases folded (``int`` -> ``INTEGER``,
  ``character varying(20)`` -> ``VARCHAR(20)``, ``decimal`` -> ``NUMERIC``);
- primary-key columns are always ``NOT NULL``;
- inline column constraints become table constraints, and unnamed constraints
  get deterministic PostgreSQL-style names (``users_pkey``,
  ``users_email_key``, ``orders_user_id_fkey``, ``users_check_<digest>``).

Every parsed schema is checked by :func:`validate_schema`, which fails closed
with a :class:`SchemaValidationError` (carrying a machine-readable ``code``)
on duplicate tables, columns, constraints or indexes, references to unknown
tables or columns, and foreign keys whose target does not exist or is not
covered by a primary key / unique constraint / unique index.  Schemas built
programmatically can be passed to :func:`validate_schema` directly.

Supported syntax is intentionally small: no schema-qualified names, index
expressions, partial indexes or ``ALTER`` statements; anything else raises
:class:`SchemaParseError`.  Only the Python standard library is used.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from typing import NamedTuple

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
    "SchemaError",
    "SchemaParseError",
    "SchemaValidationError",
    "Table",
    "normalize_type",
    "parse_schema",
    "quote_identifier",
    "render_column",
    "render_constraint",
    "render_create_index",
    "render_create_table",
    "validate_schema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY, CHECK)


class SchemaError(ValueError):
    """Base class for schema parsing and validation failures."""


class SchemaParseError(SchemaError):
    """The DDL text could not be parsed."""


class SchemaValidationError(SchemaError):
    """The schema is structurally invalid; ``code`` names the rule broken."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class Constraint:
    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    # Empty for a foreign key means "the referenced table's primary key".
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
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    @property
    def primary_key(self) -> Constraint | None:
        return next((c for c in self.constraints if c.kind == PRIMARY_KEY), None)

    @property
    def foreign_keys(self) -> tuple[Constraint, ...]:
        return tuple(c for c in self.constraints if c.kind == FOREIGN_KEY)


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)

    def indexes_for(self, table: str) -> tuple[Index, ...]:
        return tuple(index for index in self.indexes if index.table == table)


# --------------------------------------------------------------------------
# Normalization and rendering
# --------------------------------------------------------------------------

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "BOOL": "BOOLEAN",
    "DECIMAL": "NUMERIC",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
}
_TYPE_BASE_RE = re.compile(r"[A-Z_][A-Z0-9_]*(?: [A-Z_][A-Z0-9_]*)*")
_BARE_IDENTIFIER_RE = re.compile(r"[a-z_][a-z0-9_$]*")
_RESERVED_WORDS = frozenset(
    {
        "ALL", "AND", "AS", "CHECK", "COLUMN", "CONSTRAINT", "CREATE", "DEFAULT",
        "FOREIGN", "FROM", "GROUP", "IN", "INDEX", "KEY", "NOT", "NULL", "ON",
        "OR", "ORDER", "PRIMARY", "REFERENCES", "SELECT", "TABLE", "TO",
        "UNIQUE", "USER", "WHERE",
    }
)


def normalize_type(text: str) -> str:
    """Return the canonical spelling of a SQL type, e.g. ``NUMERIC(10,2)``."""
    normalized = " ".join(text.upper().split())
    normalized = re.sub(r"\s*([(),])\s*", r"\1", normalized)
    match = _TYPE_BASE_RE.match(normalized)
    if match is None:
        return normalized
    base = match.group(0)
    return _TYPE_ALIASES.get(base, base) + normalized[match.end():]


def quote_identifier(name: str) -> str:
    if _BARE_IDENTIFIER_RE.fullmatch(name) and name.upper() not in _RESERVED_WORDS:
        return name
    return '"' + name.replace('"', '""') + '"'


def _column_list(columns: tuple[str, ...]) -> str:
    return "(" + ", ".join(quote_identifier(column) for column in columns) + ")"


def render_column(column: Column) -> str:
    parts = [quote_identifier(column.name), column.type]
    if not column.nullable:
        parts.append("NOT NULL")
    if column.default is not None:
        parts.append(f"DEFAULT {column.default}")
    return " ".join(parts)


def render_constraint(constraint: Constraint) -> str:
    prefix = f"CONSTRAINT {quote_identifier(constraint.name)} "
    if constraint.kind == PRIMARY_KEY:
        return prefix + "PRIMARY KEY " + _column_list(constraint.columns)
    if constraint.kind == UNIQUE:
        return prefix + "UNIQUE " + _column_list(constraint.columns)
    if constraint.kind == CHECK:
        return prefix + f"CHECK ({constraint.expression})"
    sql = (
        prefix
        + "FOREIGN KEY "
        + _column_list(constraint.columns)
        + f" REFERENCES {quote_identifier(constraint.ref_table or '')}"
    )
    if constraint.ref_columns:
        sql += " " + _column_list(constraint.ref_columns)
    if constraint.on_delete:
        sql += f" ON DELETE {constraint.on_delete}"
    if constraint.on_update:
        sql += f" ON UPDATE {constraint.on_update}"
    return sql


def render_create_table(table: Table) -> str:
    elements = [render_column(column) for column in table.columns]
    elements.extend(render_constraint(constraint) for constraint in table.constraints)
    return f"CREATE TABLE {quote_identifier(table.name)} ({', '.join(elements)})"


def render_create_index(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return (
        f"CREATE {unique}INDEX {quote_identifier(index.name)} "
        f"ON {quote_identifier(index.table)} {_column_list(index.columns)}"
    )


# --------------------------------------------------------------------------
# Tokenizer
# --------------------------------------------------------------------------


class _Token(NamedTuple):
    kind: str  # "word", "quoted", "string", "number" or "op"
    value: str
    pos: int


_TOKEN_RE = re.compile(
    r"""
      (?P<space>\s+)
    | (?P<comment>--[^\n]*|/\*.*?\*/)
    | (?P<string>'(?:[^']|'')*')
    | (?P<quoted>"(?:[^"]|"")+"|`[^`]+`)
    | (?P<number>\d+(?:\.\d+)?)
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<op>::|<>|<=|>=|!=|\|\||[(),;.=<>+\-*/%])
    """,
    re.VERBOSE | re.DOTALL,
)


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise SchemaParseError(f"unexpected character {text[pos]!r} at offset {pos}")
        kind = match.lastgroup or ""
        value = match.group(0)
        if kind == "quoted":
            value = value[1:-1].replace('""', '"')
        if kind not in ("space", "comment"):
            tokens.append(_Token(kind, value, pos))
        pos = match.end()
    return tokens


def _render_expression(tokens: list[_Token]) -> str:
    """Join expression tokens with canonical spacing and lower-cased words."""
    out = ""
    for i, token in enumerate(tokens):
        if token.kind == "word":
            text = token.value.lower()
        elif token.kind == "quoted":
            text = quote_identifier(token.value.lower())
        else:
            text = token.value
        previous = tokens[i - 1] if i else None
        before_sign = tokens[i - 2] if i >= 2 else None
        glue = " "
        if previous is None or text in (",", ")", ".", "::") or previous.value in ("(", ".", "::"):
            glue = ""
        elif text == "(" and previous.kind in ("word", "quoted"):
            glue = ""
        elif previous.value in ("-", "+") and (
            before_sign is None or (before_sign.kind == "op" and before_sign.value != ")")
        ):
            glue = ""  # unary sign
        out += glue + text
    return out


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------

_COLUMN_STOP_WORDS = frozenset(
    {"NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK", "CONSTRAINT"}
)
_TABLE_CONSTRAINT_WORDS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"})
_CONSTRAINT_ORDER = {kind: rank for rank, kind in enumerate(CONSTRAINT_KINDS)}


def _default_constraint_name(
    table: str, kind: str, columns: tuple[str, ...], expression: str | None
) -> str:
    if kind == PRIMARY_KEY:
        return f"{table}_pkey"
    if kind == CHECK:
        digest = hashlib.sha1((expression or "").encode("utf-8")).hexdigest()[:8]
        return f"{table}_check_{digest}"
    suffix = "key" if kind == UNIQUE else "fkey"
    return f"{table}_{'_'.join(columns)}_{suffix}"


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    # -- cursor helpers ----------------------------------------------------

    def at_end(self) -> bool:
        return self._pos >= len(self._tokens)

    def _peek(self) -> _Token:
        if self.at_end():
            raise SchemaParseError("unexpected end of input")
        return self._tokens[self._pos]

    def _next(self) -> _Token:
        token = self._peek()
        self._pos += 1
        return token

    def _peek_word(self) -> str | None:
        if self.at_end():
            return None
        token = self._tokens[self._pos]
        return token.value.upper() if token.kind == "word" else None

    def _error(self, expected: str) -> SchemaParseError:
        if self.at_end():
            return SchemaParseError(f"expected {expected}, got end of input")
        token = self._tokens[self._pos]
        return SchemaParseError(f"expected {expected}, got {token.value!r} at offset {token.pos}")

    def _at_op(self, *ops: str) -> bool:
        if self.at_end():
            return False
        token = self._tokens[self._pos]
        return token.kind == "op" and token.value in ops

    def accept_op(self, op: str) -> bool:
        if self._at_op(op):
            self._pos += 1
            return True
        return False

    def _expect_op(self, op: str) -> None:
        if not self.accept_op(op):
            raise self._error(repr(op))

    def _accept_word(self, word: str) -> bool:
        if self._peek_word() == word:
            self._pos += 1
            return True
        return False

    def _expect_word(self, word: str) -> None:
        if not self._accept_word(word):
            raise self._error(word)

    def _ident(self) -> str:
        if not self.at_end() and self._tokens[self._pos].kind in ("word", "quoted"):
            return self._next().value.lower()
        raise self._error("identifier")

    def _ident_list(self) -> tuple[str, ...]:
        self._expect_op("(")
        names = [self._ident()]
        while self.accept_op(","):
            names.append(self._ident())
        self._expect_op(")")
        return tuple(names)

    def _collect(self, stop_words: frozenset[str], *, take_first: bool = False) -> list[_Token]:
        """Collect tokens up to a depth-0 ``,``/``)`` or stop word."""
        collected: list[_Token] = []
        depth = 0
        while True:
            token = self._peek()
            if depth == 0 and not (take_first and not collected):
                if token.kind == "op" and token.value in (",", ")"):
                    return collected
                if token.kind == "word" and token.value.upper() in stop_words:
                    return collected
            if token.kind == "op" and token.value == ";":
                raise self._error("')'")
            if token.kind == "op" and token.value == "(":
                depth += 1
            elif token.kind == "op" and token.value == ")":
                depth -= 1
            collected.append(self._next())

    def _parenthesized_expression(self) -> str:
        self._expect_op("(")
        tokens = self._collect(frozenset())
        self._expect_op(")")
        if not tokens:
            raise SchemaParseError("empty CHECK expression")
        return _render_expression(tokens)

    # -- statements --------------------------------------------------------

    def parse_statement(self) -> Table | Index:
        self._expect_word("CREATE")
        if self._accept_word("TABLE"):
            statement: Table | Index = self._create_table()
        elif self._accept_word("UNIQUE"):
            self._expect_word("INDEX")
            statement = self._create_index(unique=True)
        elif self._accept_word("INDEX"):
            statement = self._create_index(unique=False)
        else:
            raise self._error("TABLE or INDEX")
        if not self.at_end():
            self._expect_op(";")
        return statement

    def _if_not_exists(self) -> None:
        if self._accept_word("IF"):
            self._expect_word("NOT")
            self._expect_word("EXISTS")

    def _create_index(self, *, unique: bool) -> Index:
        self._if_not_exists()
        name = self._ident()
        self._expect_word("ON")
        table = self._ident()
        return Index(name=name, table=table, columns=self._ident_list(), unique=unique)

    def _create_table(self) -> Table:
        self._if_not_exists()
        name = self._ident()
        self._expect_op("(")
        columns: list[Column] = []
        constraints: list[Constraint] = []
        while True:
            if self._peek_word() in _TABLE_CONSTRAINT_WORDS:
                constraints.append(self._constraint(name))
            else:
                column, inline = self._column(name)
                columns.append(column)
                constraints.extend(inline)
            if not self.accept_op(","):
                break
        self._expect_op(")")
        primary_key = {
            column for c in constraints if c.kind == PRIMARY_KEY for column in c.columns
        }
        columns = [
            replace(column, nullable=False) if column.name in primary_key else column
            for column in columns
        ]
        constraints.sort(key=lambda c: (_CONSTRAINT_ORDER[c.kind], c.name))
        return Table(name=name, columns=tuple(columns), constraints=tuple(constraints))

    def _column(self, table: str) -> tuple[Column, list[Constraint]]:
        name = self._ident()
        type_tokens = self._collect(_COLUMN_STOP_WORDS)
        if not type_tokens:
            raise SchemaParseError(f"column {table}.{name} has no type")
        column_type = normalize_type(" ".join(token.value for token in type_tokens))
        nullable = True
        default: str | None = None
        constraints: list[Constraint] = []
        while not self._at_op(",", ")"):
            if self._accept_word("NOT"):
                self._expect_word("NULL")
                nullable = False
            elif self._accept_word("NULL"):
                nullable = True
            elif self._accept_word("DEFAULT"):
                default = _render_expression(self._collect(_COLUMN_STOP_WORDS, take_first=True))
            else:
                constraints.append(self._constraint(table, column=name))
        return Column(name, column_type, nullable, default), constraints

    def _constraint(self, table: str, column: str | None = None) -> Constraint:
        """Parse a table constraint, or an inline one when ``column`` is given."""
        name = self._ident() if self._accept_word("CONSTRAINT") else None
        columns: tuple[str, ...] = (column,) if column else ()
        ref_table: str | None = None
        ref_columns: tuple[str, ...] = ()
        actions: dict[str, str] = {}
        expression: str | None = None
        if self._accept_word("PRIMARY"):
            self._expect_word("KEY")
            kind = PRIMARY_KEY
            columns = columns or self._ident_list()
        elif self._accept_word("UNIQUE"):
            kind = UNIQUE
            columns = columns or self._ident_list()
        elif self._accept_word("CHECK"):
            kind = CHECK
            columns = ()
            expression = self._parenthesized_expression()
        elif (column is None and self._accept_word("FOREIGN")) or (
            column is not None and self._peek_word() == "REFERENCES"
        ):
            kind = FOREIGN_KEY
            if column is None:
                self._expect_word("KEY")
                columns = self._ident_list()
            self._expect_word("REFERENCES")
            ref_table = self._ident()
            if self._at_op("("):
                ref_columns = self._ident_list()
            while self._accept_word("ON"):
                event = self._peek_word()
                if event not in ("DELETE", "UPDATE"):
                    raise self._error("DELETE or UPDATE")
                self._pos += 1
                actions[event] = self._referential_action()
        else:
            raise self._error("constraint")
        return Constraint(
            name=name or _default_constraint_name(table, kind, columns, expression),
            kind=kind,
            columns=columns,
            ref_table=ref_table,
            ref_columns=ref_columns,
            on_delete=actions.get("DELETE"),
            on_update=actions.get("UPDATE"),
            expression=expression,
        )

    def _referential_action(self) -> str:
        for action in ("CASCADE", "RESTRICT"):
            if self._accept_word(action):
                return action
        if self._accept_word("SET"):
            for action in ("NULL", "DEFAULT"):
                if self._accept_word(action):
                    return f"SET {action}"
        elif self._accept_word("NO"):
            self._expect_word("ACTION")
            return "NO ACTION"
        raise self._error("referential action")


def parse_schema(ddl: str) -> Schema:
    """Parse DDL text into a validated, normalized :class:`Schema`."""
    parser = _Parser(_tokenize(ddl))
    tables: list[Table] = []
    indexes: list[Index] = []
    while not parser.at_end():
        if parser.accept_op(";"):
            continue
        statement = parser.parse_statement()
        if isinstance(statement, Table):
            tables.append(statement)
        else:
            indexes.append(statement)
    schema = Schema(tables=tuple(tables), indexes=tuple(indexes))
    validate_schema(schema)
    return schema


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def _check_columns_exist(table: Table, columns: tuple[str, ...], owner: str) -> None:
    for column in columns:
        if table.column(column) is None:
            raise SchemaValidationError(
                "unknown_column", f"{owner} references unknown column {table.name}.{column}"
            )


def _unique_keys(schema: Schema, table: Table) -> set[frozenset[str]]:
    keys = {
        frozenset(c.columns) for c in table.constraints if c.kind in (PRIMARY_KEY, UNIQUE)
    }
    keys.update(frozenset(i.columns) for i in schema.indexes_for(table.name) if i.unique)
    return keys


def _validate_foreign_key(schema: Schema, table: Table, fk: Constraint) -> None:
    owner = f"foreign key {fk.name} on {table.name}"
    target = schema.table(fk.ref_table or "")
    if target is None:
        raise SchemaValidationError(
            "invalid_foreign_key", f"{owner} references unknown table {fk.ref_table}"
        )
    ref_columns = fk.ref_columns
    if not ref_columns:
        if target.primary_key is None:
            raise SchemaValidationError(
                "invalid_foreign_key", f"{owner} targets {target.name}, which has no primary key"
            )
        ref_columns = target.primary_key.columns
    missing = [column for column in ref_columns if target.column(column) is None]
    if missing:
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"{owner} references unknown column {target.name}.{missing[0]}",
        )
    if len(ref_columns) != len(fk.columns):
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"{owner} maps {len(fk.columns)} column(s) to {len(ref_columns)}",
        )
    if frozenset(ref_columns) not in _unique_keys(schema, target):
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"{owner} targets {target.name}{_column_list(ref_columns)}, "
            "which is not a primary key or unique key",
        )


def validate_schema(schema: Schema) -> None:
    """Raise :class:`SchemaValidationError` if ``schema`` is inconsistent."""
    seen_tables: set[str] = set()
    for table in schema.tables:
        if table.name in seen_tables:
            raise SchemaValidationError("duplicate_table", f"duplicate table {table.name}")
        seen_tables.add(table.name)
        if not table.columns:
            raise SchemaValidationError("empty_table", f"table {table.name} has no columns")
        seen_columns: set[str] = set()
        for column in table.columns:
            if column.name in seen_columns:
                raise SchemaValidationError(
                    "duplicate_column", f"duplicate column {table.name}.{column.name}"
                )
            seen_columns.add(column.name)
        if sum(c.kind == PRIMARY_KEY for c in table.constraints) > 1:
            raise SchemaValidationError(
                "multiple_primary_keys", f"table {table.name} has more than one primary key"
            )
        seen_constraints: set[str] = set()
        for constraint in table.constraints:
            if constraint.name in seen_constraints:
                raise SchemaValidationError(
                    "duplicate_constraint",
                    f"duplicate constraint {constraint.name} on {table.name}",
                )
            seen_constraints.add(constraint.name)
            _check_columns_exist(table, constraint.columns, f"constraint {constraint.name}")

    seen_indexes: set[str] = set()
    for index in schema.indexes:
        if index.name in seen_indexes:
            raise SchemaValidationError("duplicate_index", f"duplicate index {index.name}")
        seen_indexes.add(index.name)
        table = schema.table(index.table)
        if table is None:
            raise SchemaValidationError(
                "unknown_table", f"index {index.name} references unknown table {index.table}"
            )
        _check_columns_exist(table, index.columns, f"index {index.name}")

    for table in schema.tables:
        for fk in table.foreign_keys:
            _validate_foreign_key(schema, table, fk)
