"""Structured DDL parser and normalized SQL schema model.

Pure standard library and purely static: SQL text is tokenised and parsed, never
executed.

:func:`parseDdl` reads PostgreSQL-flavoured DDL and returns a validated,
normalized :class:`Schema`.  The statements understood are:

- ``CREATE TABLE [IF NOT EXISTS] name (column definitions, table constraints)``
- ``CREATE [UNIQUE] INDEX [CONCURRENTLY] [IF NOT EXISTS] name ON table
  [USING method] (elements) [WHERE predicate]``
- ``ALTER TABLE name ADD [CONSTRAINT name] <table constraint>``

Any other statement, and any unrecognised clause, raises :class:`DdlParseError`
(the parser fails closed instead of silently ignoring DDL it cannot model).

Normalization
-------------
- Unquoted identifiers are lower-cased; quoted identifiers (``"x"``, ```x```,
  ``[x]``) keep their case.  Qualified names are joined with ``.``.
- Types are upper-cased, whitespace-collapsed and alias-folded (``INT`` ->
  ``INTEGER``, ``BOOL`` -> ``BOOLEAN``, ``CHARACTER VARYING(20)`` ->
  ``VARCHAR(20)``, ``DECIMAL`` -> ``NUMERIC``, ``TIMESTAMP WITH TIME ZONE`` ->
  ``TIMESTAMPTZ`` ...).
- Inline column constraints (``PRIMARY KEY``, ``UNIQUE``, ``REFERENCES``,
  ``CHECK``) become table-level :class:`Constraint` records, so inline and
  table-level spellings of the same schema compare equal.  Unnamed constraints
  receive deterministic PostgreSQL-style names (``users_pkey``,
  ``users_email_key``, ``orders_user_id_fkey``, ``users_check_<hash>``).
- Primary-key columns are ``NOT NULL``.  A foreign key that omits the
  referenced columns resolves to the referenced table's primary key.
- Tables are ordered by name, indexes by name, constraints by name.

Validation
----------
:func:`buildSchema` (used by :func:`parseDdl`) and :func:`validateSchema` fail
closed with :class:`SchemaValidationError`, whose ``code`` is one of
:data:`VALIDATION_CODES`, on duplicate table, column, index or constraint
names, multiple primary keys, references to unknown columns, and invalid
foreign-key targets (unknown table, unknown column, arity mismatch, or target
columns not covered by a primary key / unique constraint / unique index).
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CHECK",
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
    "SchemaValidationError",
    "Table",
    "buildSchema",
    "build_schema",
    "normalizeType",
    "normalize_type",
    "parseDdl",
    "parse_ddl",
    "quoteIdentifier",
    "renderColumnDefinition",
    "renderConstraint",
    "renderCreateIndex",
    "renderCreateTable",
    "splitType",
    "validateSchema",
    "validate_schema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"

#: Constraint kinds, in the order they are rendered inside ``CREATE TABLE``.
CONSTRAINT_KINDS: tuple[str, ...] = (PRIMARY_KEY, UNIQUE, CHECK, FOREIGN_KEY)

#: Every ``code`` a :class:`SchemaValidationError` can carry.
VALIDATION_CODES: tuple[str, ...] = (
    "duplicate_table",
    "duplicate_column",
    "duplicate_index",
    "duplicate_constraint",
    "empty_table",
    "multiple_primary_keys",
    "unknown_constraint_column",
    "unknown_index_table",
    "unknown_index_column",
    "invalid_foreign_key_table",
    "invalid_foreign_key_column",
    "invalid_foreign_key_arity",
    "invalid_foreign_key_target",
)

_REFERENTIAL_ACTIONS = ("CASCADE", "RESTRICT", "NO ACTION", "SET NULL", "SET DEFAULT")


# --------------------------------------------------------------------------- errors


class DdlParseError(ValueError):
    """The DDL text could not be parsed into the schema model."""

    def __init__(self, message: str, position: int | None = None) -> None:
        self.position = position
        suffix = f" (at offset {position})" if position is not None else ""
        super().__init__(message + suffix)


class SchemaValidationError(ValueError):
    """The schema is structurally invalid; ``code`` is in :data:`VALIDATION_CODES`."""

    def __init__(self, code: str, message: str, *, table: str | None = None, subject: str | None = None) -> None:
        if code not in VALIDATION_CODES:  # pragma: no cover - programming error
            raise AssertionError(f"unknown validation code {code!r}")
        self.code = code
        self.table = table
        self.subject = subject
        super().__init__(f"{code}: {message}")


# --------------------------------------------------------------------------- model


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "data_type": self.data_type, "nullable": self.nullable, "default": self.default}


@dataclass(frozen=True)
class Constraint:
    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    expression: str | None = None
    on_delete: str | None = None
    on_update: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "columns": list(self.columns),
            "ref_table": self.ref_table,
            "ref_columns": list(self.ref_columns),
            "expression": self.expression,
            "on_delete": self.on_delete,
            "on_update": self.on_update,
        }


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    elements: tuple[str, ...]
    unique: bool = False
    method: str | None = None
    where: str | None = None

    @property
    def columns(self) -> tuple[str, ...]:
        """Plain column names among the elements (expression elements excluded)."""
        names = []
        for element in self.elements:
            name = _element_column(element)
            if name is not None:
                names.append(name)
        return tuple(names)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "table": self.table,
            "elements": list(self.elements),
            "unique": self.unique,
            "method": self.method,
            "where": self.where,
        }


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        for column in self.columns:
            if column.name == name:
                return column
        return None

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    @property
    def primary_key(self) -> Constraint | None:
        for constraint in self.constraints:
            if constraint.kind == PRIMARY_KEY:
                return constraint
        return None

    @property
    def foreign_keys(self) -> tuple[Constraint, ...]:
        return tuple(c for c in self.constraints if c.kind == FOREIGN_KEY)

    def constraint(self, name: str) -> Constraint | None:
        for constraint in self.constraints:
            if constraint.name == name:
                return constraint
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "columns": [column.to_dict() for column in self.columns],
            "constraints": [constraint.to_dict() for constraint in self.constraints],
        }


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        for table in self.tables:
            if table.name == name:
                return table
        return None

    def index(self, name: str) -> Index | None:
        for index in self.indexes:
            if index.name == name:
                return index
        return None

    @property
    def table_names(self) -> tuple[str, ...]:
        return tuple(table.name for table in self.tables)

    def indexes_for(self, table: str) -> tuple[Index, ...]:
        return tuple(index for index in self.indexes if index.table == table)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tables": [table.to_dict() for table in self.tables],
            "indexes": [index.to_dict() for index in self.indexes],
        }


# --------------------------------------------------------------------------- tokenizer


@dataclass(frozen=True)
class _Token:
    kind: str  # word | qident | string | number | op
    value: str
    pos: int

    @property
    def upper(self) -> str:
        return self.value.upper() if self.kind == "word" else ""


_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<line_comment>--[^\n]*)
  | (?P<block_comment>/\*.*?\*/)
  | (?P<string>'(?:[^']|'')*')
  | (?P<dq>"(?:[^"]|"")+")
  | (?P<bq>`[^`]+`)
  | (?P<br>\[[^\]]+\])
  | (?P<number>\d+(?:\.\d+)?)
  | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
  | (?P<op>::|<=|>=|<>|!=|\|\||[(),;.+\-*/<>=%])
    """,
    re.VERBOSE | re.DOTALL,
)


def _tokenize(sql: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    length = len(sql)
    while pos < length:
        match = _TOKEN_RE.match(sql, pos)
        if match is None:
            if sql.startswith("/*", pos):
                raise DdlParseError("unterminated block comment", pos)
            if sql[pos] in "'\"`[":
                raise DdlParseError("unterminated quoted literal or identifier", pos)
            raise DdlParseError(f"unexpected character {sql[pos]!r}", pos)
        kind = match.lastgroup or ""
        text = match.group()
        if kind == "dq":
            tokens.append(_Token("qident", text[1:-1].replace('""', '"'), pos))
        elif kind in ("bq", "br"):
            tokens.append(_Token("qident", text[1:-1], pos))
        elif kind in ("string", "number", "word", "op"):
            tokens.append(_Token(kind, text, pos))
        pos = match.end()
    return tokens


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = []
    current: list[_Token] = []
    depth = 0
    for token in tokens:
        if token.kind == "op" and token.value == "(":
            depth += 1
        elif token.kind == "op" and token.value == ")":
            depth -= 1
            if depth < 0:
                raise DdlParseError("unbalanced ')'", token.pos)
        if token.kind == "op" and token.value == ";" and depth == 0:
            if current:
                statements.append(current)
            current = []
            continue
        current.append(token)
    if depth != 0:
        raise DdlParseError("unbalanced '('", tokens[-1].pos if tokens else None)
    if current:
        statements.append(current)
    return statements


class _Cursor:
    def __init__(self, tokens: Sequence[_Token], end_pos: int | None = None) -> None:
        self.tokens = list(tokens)
        self.index = 0
        self.end_pos = end_pos if end_pos is not None else (tokens[-1].pos if tokens else 0)

    def peek(self, offset: int = 0) -> _Token | None:
        position = self.index + offset
        return self.tokens[position] if position < len(self.tokens) else None

    def at_end(self) -> bool:
        return self.index >= len(self.tokens)

    def next(self) -> _Token:
        token = self.peek()
        if token is None:
            raise DdlParseError("unexpected end of statement", self.end_pos)
        self.index += 1
        return token

    def is_word(self, *words: str) -> bool:
        for offset, word in enumerate(words):
            token = self.peek(offset)
            if token is None or token.upper != word:
                return False
        return True

    def accept_word(self, *words: str) -> bool:
        if self.is_word(*words):
            self.index += len(words)
            return True
        return False

    def expect_word(self, *words: str) -> None:
        if not self.accept_word(*words):
            token = self.peek()
            found = token.value if token else "end of statement"
            raise DdlParseError(f"expected {' '.join(words)}, found {found!r}", token.pos if token else self.end_pos)

    def is_op(self, value: str) -> bool:
        token = self.peek()
        return token is not None and token.kind == "op" and token.value == value

    def expect_op(self, value: str) -> _Token:
        token = self.peek()
        if token is None or token.kind != "op" or token.value != value:
            found = token.value if token else "end of statement"
            raise DdlParseError(f"expected {value!r}, found {found!r}", token.pos if token else self.end_pos)
        self.index += 1
        return token

    def paren_group(self) -> list[_Token]:
        """Consume ``( ... )`` and return the inner tokens."""
        self.expect_op("(")
        depth = 1
        inner: list[_Token] = []
        while True:
            token = self.next()
            if token.kind == "op" and token.value == "(":
                depth += 1
            elif token.kind == "op" and token.value == ")":
                depth -= 1
                if depth == 0:
                    return inner
            inner.append(token)

    def expect_end(self) -> None:
        token = self.peek()
        if token is not None:
            raise DdlParseError(f"unexpected {token.value!r}", token.pos)


def _split_commas(tokens: Sequence[_Token]) -> list[list[_Token]]:
    items: list[list[_Token]] = []
    current: list[_Token] = []
    depth = 0
    for token in tokens:
        if token.kind == "op" and token.value == "(":
            depth += 1
        elif token.kind == "op" and token.value == ")":
            depth -= 1
        if token.kind == "op" and token.value == "," and depth == 0:
            items.append(current)
            current = []
            continue
        current.append(token)
    items.append(current)
    return items


# --------------------------------------------------------------------------- identifiers & rendering

_BARE_IDENT = re.compile(r"^[a-z_][a-z0-9_$]*$")

_RESERVED = frozenset(
    {
        "all", "and", "any", "as", "asc", "both", "case", "cast", "check", "column", "constraint", "create",
        "current_date", "current_time", "current_timestamp", "current_user", "default", "desc", "distinct",
        "do", "else", "end", "except", "false", "fetch", "for", "foreign", "from", "grant", "group", "having",
        "in", "index", "into", "is", "join", "key", "leading", "limit", "not", "null", "offset", "on", "only",
        "or", "order", "primary", "references", "select", "table", "then", "to", "trailing", "true", "union",
        "unique", "user", "using", "when", "where", "with",
    }
)


def quoteIdentifier(name: str) -> str:
    """Render a (possibly ``.``-qualified) normalized identifier as SQL."""
    parts = []
    for part in name.split("."):
        if _BARE_IDENT.match(part) and part not in _RESERVED:
            parts.append(part)
        else:
            parts.append('"' + part.replace('"', '""') + '"')
    return ".".join(parts)


def _ident_value(token: _Token) -> str:
    if token.kind == "word":
        return token.value.lower()
    if token.kind == "qident":
        if "." in token.value:
            raise DdlParseError("quoted identifiers containing '.' are not supported", token.pos)
        return token.value
    raise DdlParseError(f"expected identifier, found {token.value!r}", token.pos)


def _qualified_name(cursor: _Cursor) -> str:
    parts = [_ident_value(cursor.next())]
    while cursor.is_op("."):
        cursor.next()
        parts.append(_ident_value(cursor.next()))
    return ".".join(parts)


def _identifier_list(tokens: Sequence[_Token]) -> tuple[str, ...]:
    names = []
    for item in _split_commas(tokens):
        cursor = _Cursor(item)
        if cursor.at_end():
            raise DdlParseError("empty identifier in column list", tokens[0].pos if tokens else None)
        names.append(_ident_value(cursor.next()))
        cursor.accept_word("ASC") or cursor.accept_word("DESC")
        cursor.expect_end()
    return tuple(names)


def _render_tokens(tokens: Sequence[_Token]) -> str:
    """Render expression tokens in a canonical spacing (bare words lower-cased)."""
    out: list[str] = []
    previous: _Token | None = None
    for token in tokens:
        if token.kind == "word":
            text = token.value.lower()
        elif token.kind == "qident":
            text = quoteIdentifier(token.value) if "." not in token.value else '"' + token.value + '"'
        else:
            text = token.value
        if previous is None:
            out.append(text)
        elif token.kind == "op" and token.value in (")", ",", ".", "::"):
            out.append(text)
        elif previous.kind == "op" and previous.value in ("(", ".", "::"):
            out.append(text)
        elif token.kind == "op" and token.value == "(" and previous.kind in ("word", "qident"):
            out.append(text)
        else:
            out.append(" " + text)
        previous = token
    return "".join(out)


# --------------------------------------------------------------------------- types

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "CHARACTER VARYING": "VARCHAR",
    "CHAR VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
    "DECIMAL": "NUMERIC",
    "DEC": "NUMERIC",
    "FLOAT8": "DOUBLE PRECISION",
    "DOUBLE": "DOUBLE PRECISION",
    "FLOAT4": "REAL",
    "TIMESTAMP WITH TIME ZONE": "TIMESTAMPTZ",
    "TIMESTAMP WITHOUT TIME ZONE": "TIMESTAMP",
    "TIME WITH TIME ZONE": "TIMETZ",
    "TIME WITHOUT TIME ZONE": "TIME",
    "SERIAL4": "SERIAL",
    "SERIAL8": "BIGSERIAL",
    "SERIAL2": "SMALLSERIAL",
}

#: Normalized multi-word type names; any other multi-word type text is rejected.
_MULTIWORD_TYPES = frozenset({"DOUBLE PRECISION", "BIT VARYING", "TIMESTAMPTZ", "TIMETZ"})

_TYPE_RE = re.compile(r"^([A-Z][A-Z0-9_ ]*?)(?:\(([^()]*)\))?$")


def normalizeType(text: str) -> str:
    """Normalize a type spelling such as ``character varying ( 20 )`` -> ``VARCHAR(20)``."""
    collapsed = re.sub(r"\s+", " ", text.strip().upper())
    collapsed = re.sub(r"\s*\(\s*", "(", collapsed)
    collapsed = re.sub(r"\s*\)", ")", collapsed)
    collapsed = re.sub(r"\s*,\s*", ",", collapsed)
    # "TIMESTAMP(3) WITH TIME ZONE" -> "TIMESTAMP WITH TIME ZONE(3)" for alias folding
    match = re.match(r"^(TIMESTAMP|TIME)\((\d+)\)( WITH(?:OUT)? TIME ZONE)$", collapsed)
    if match:
        collapsed = f"{match.group(1)}{match.group(3)}({match.group(2)})"
    match = _TYPE_RE.match(collapsed)
    if not match:
        return collapsed
    base, params = match.group(1).strip(), match.group(2)
    base = _TYPE_ALIASES.get(base, base)
    return f"{base}({params})" if params is not None else base


normalize_type = normalizeType


def splitType(data_type: str) -> tuple[str, tuple[int, ...] | None]:
    """Split a normalized type into its base name and integer parameters."""
    match = _TYPE_RE.match(data_type)
    if not match:
        return data_type, None
    base, params = match.group(1).strip(), match.group(2)
    if params is None:
        return base, None
    try:
        return base, tuple(int(part) for part in params.split(","))
    except ValueError:
        return base, None


def _render_type(tokens: Sequence[_Token]) -> str:
    pieces: list[str] = []
    for token in tokens:
        if token.kind == "op" and token.value in "(),":
            pieces.append(token.value)
        elif token.kind in ("word", "number"):
            pieces.append(" " + token.value)
        elif token.kind == "qident":
            pieces.append(" " + token.value)
        else:
            raise DdlParseError(f"unexpected {token.value!r} in column type", token.pos)
    data_type = normalizeType("".join(pieces))
    base, _params = splitType(data_type)
    if " " in base and base not in _MULTIWORD_TYPES:
        raise DdlParseError(f"unsupported column type or clause {data_type!r}", tokens[0].pos)
    return data_type


# --------------------------------------------------------------------------- parsing

_COLUMN_STOP_WORDS = frozenset(
    {"NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK", "CONSTRAINT"}
)
_TABLE_CONSTRAINT_WORDS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"})


@dataclass
class _RawConstraint:
    name: str | None
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    expression: str | None = None
    on_delete: str | None = None
    on_update: str | None = None


def _referential_action(cursor: _Cursor) -> str:
    for action in _REFERENTIAL_ACTIONS:
        if cursor.accept_word(*action.split()):
            return action
    token = cursor.peek()
    raise DdlParseError("expected a referential action", token.pos if token else cursor.end_pos)


def _references(cursor: _Cursor, raw: _RawConstraint) -> None:
    raw.ref_table = _qualified_name(cursor)
    if cursor.is_op("("):
        raw.ref_columns = _identifier_list(cursor.paren_group())
    while True:
        if cursor.accept_word("ON", "DELETE"):
            raw.on_delete = _referential_action(cursor)
        elif cursor.accept_word("ON", "UPDATE"):
            raw.on_update = _referential_action(cursor)
        else:
            break


def _table_constraint(cursor: _Cursor) -> _RawConstraint:
    name = None
    if cursor.accept_word("CONSTRAINT"):
        name = _ident_value(cursor.next())
    if cursor.accept_word("PRIMARY", "KEY"):
        return _RawConstraint(name, PRIMARY_KEY, _identifier_list(cursor.paren_group()))
    if cursor.accept_word("UNIQUE"):
        return _RawConstraint(name, UNIQUE, _identifier_list(cursor.paren_group()))
    if cursor.accept_word("CHECK"):
        return _RawConstraint(name, CHECK, expression=_render_tokens(cursor.paren_group()))
    if cursor.accept_word("FOREIGN", "KEY"):
        raw = _RawConstraint(name, FOREIGN_KEY, _identifier_list(cursor.paren_group()))
        cursor.expect_word("REFERENCES")
        _references(cursor, raw)
        return raw
    token = cursor.peek()
    raise DdlParseError("expected a table constraint", token.pos if token else cursor.end_pos)


def _column_definition(cursor: _Cursor) -> tuple[Column, list[_RawConstraint]]:
    name = _ident_value(cursor.next())
    type_tokens: list[_Token] = []
    depth = 0
    while not cursor.at_end():
        token = cursor.peek()
        assert token is not None
        if depth == 0 and token.upper in _COLUMN_STOP_WORDS:
            break
        if token.kind == "op" and token.value == "(":
            depth += 1
        elif token.kind == "op" and token.value == ")":
            depth -= 1
        type_tokens.append(cursor.next())
    if not type_tokens:
        raise DdlParseError(f"column {name!r} has no type", cursor.end_pos)
    data_type = _render_type(type_tokens)
    nullable = True
    default: str | None = None
    constraints: list[_RawConstraint] = []
    while not cursor.at_end():
        constraint_name = None
        if cursor.accept_word("CONSTRAINT"):
            constraint_name = _ident_value(cursor.next())
        if cursor.accept_word("NOT", "NULL"):
            nullable = False
        elif cursor.accept_word("NULL"):
            nullable = True
        elif cursor.accept_word("DEFAULT"):
            expr: list[_Token] = []
            depth = 0
            while not cursor.at_end():
                token = cursor.peek()
                assert token is not None
                if depth == 0 and token.upper in _COLUMN_STOP_WORDS:
                    break
                if token.kind == "op" and token.value == "(":
                    depth += 1
                elif token.kind == "op" and token.value == ")":
                    depth -= 1
                expr.append(cursor.next())
            if not expr:
                raise DdlParseError(f"column {name!r} has an empty DEFAULT", cursor.end_pos)
            default = _render_tokens(expr)
        elif cursor.accept_word("PRIMARY", "KEY"):
            cursor.accept_word("ASC") or cursor.accept_word("DESC")
            constraints.append(_RawConstraint(constraint_name, PRIMARY_KEY, (name,)))
        elif cursor.accept_word("UNIQUE"):
            constraints.append(_RawConstraint(constraint_name, UNIQUE, (name,)))
        elif cursor.accept_word("CHECK"):
            constraints.append(_RawConstraint(constraint_name, CHECK, expression=_render_tokens(cursor.paren_group())))
        elif cursor.accept_word("REFERENCES"):
            raw = _RawConstraint(constraint_name, FOREIGN_KEY, (name,))
            _references(cursor, raw)
            constraints.append(raw)
        else:
            token = cursor.peek()
            assert token is not None
            raise DdlParseError(f"unsupported column clause {token.value!r}", token.pos)
    return Column(name, data_type, nullable, default), constraints


def _auto_constraint_name(table: str, raw: _RawConstraint) -> str:
    base = table.replace(".", "_")
    if raw.kind == PRIMARY_KEY:
        return f"{base}_pkey"
    if raw.kind == UNIQUE:
        return f"{base}_{'_'.join(raw.columns)}_key"
    if raw.kind == FOREIGN_KEY:
        return f"{base}_{'_'.join(raw.columns)}_fkey"
    digest = hashlib.sha1((raw.expression or "").encode("utf-8")).hexdigest()[:8]
    return f"{base}_check_{digest}"


def _finish_constraint(table: str, raw: _RawConstraint) -> Constraint:
    return Constraint(
        name=raw.name or _auto_constraint_name(table, raw),
        kind=raw.kind,
        columns=raw.columns,
        ref_table=raw.ref_table,
        ref_columns=raw.ref_columns,
        expression=raw.expression,
        on_delete=raw.on_delete,
        on_update=raw.on_update,
    )


def _create_table(cursor: _Cursor) -> Table:
    cursor.accept_word("IF", "NOT", "EXISTS")
    name = _qualified_name(cursor)
    body = cursor.paren_group()
    cursor.expect_end()
    columns: list[Column] = []
    raws: list[_RawConstraint] = []
    for item in _split_commas(body):
        if not item:
            raise DdlParseError(f"empty element in CREATE TABLE {name}", cursor.end_pos)
        item_cursor = _Cursor(item)
        if item[0].upper in _TABLE_CONSTRAINT_WORDS:
            raws.append(_table_constraint(item_cursor))
        else:
            column, inline = _column_definition(item_cursor)
            columns.append(column)
            raws.extend(inline)
        item_cursor.expect_end()
    return Table(name, tuple(columns), tuple(_finish_constraint(name, raw) for raw in raws))


def _index_elements(tokens: Sequence[_Token]) -> tuple[str, ...]:
    elements = []
    for item in _split_commas(tokens):
        if not item:
            raise DdlParseError("empty index element", tokens[0].pos if tokens else None)
        if len(item) <= 2 and item[0].kind in ("word", "qident") and (
            len(item) == 1 or item[1].upper in ("ASC", "DESC")
        ):
            element = quoteIdentifier(_ident_value(item[0]))
            if len(item) == 2:
                element += " " + item[1].upper
            elements.append(element)
        else:
            elements.append(_render_tokens(item))
    return tuple(elements)


def _element_column(element: str) -> str | None:
    match = re.match(r'^(?:"((?:[^"]|"")+)"|([a-z_][a-z0-9_$]*))(?: (?:ASC|DESC))?$', element)
    if not match:
        return None
    return match.group(1).replace('""', '"') if match.group(1) is not None else match.group(2)


def _create_index(cursor: _Cursor, unique: bool) -> Index:
    cursor.accept_word("CONCURRENTLY")
    cursor.accept_word("IF", "NOT", "EXISTS")
    if cursor.is_word("ON"):
        raise DdlParseError("indexes must be named", cursor.peek().pos)  # type: ignore[union-attr]
    name = _qualified_name(cursor)
    cursor.expect_word("ON")
    cursor.accept_word("ONLY")
    table = _qualified_name(cursor)
    method = None
    if cursor.accept_word("USING"):
        method = _ident_value(cursor.next())
    elements = _index_elements(cursor.paren_group())
    where = None
    if cursor.accept_word("WHERE"):
        rest = cursor.tokens[cursor.index:]
        if not rest:
            raise DdlParseError("empty WHERE clause", cursor.end_pos)
        where = _render_tokens(rest)
        cursor.index = len(cursor.tokens)
    cursor.expect_end()
    return Index(name, table, elements, unique, method, where)


def parseDdl(sql: str) -> Schema:
    """Parse DDL text into a validated, normalized :class:`Schema`."""
    if not isinstance(sql, str):
        raise TypeError("sql must be a str")
    tokens = _tokenize(sql)
    tables: list[Table] = []
    indexes: list[Index] = []
    alters: list[tuple[str, _RawConstraint, int]] = []
    for statement in _split_statements(tokens):
        cursor = _Cursor(statement)
        if cursor.accept_word("CREATE"):
            if cursor.accept_word("TABLE"):
                tables.append(_create_table(cursor))
                continue
            unique = cursor.accept_word("UNIQUE")
            if cursor.accept_word("INDEX"):
                indexes.append(_create_index(cursor, unique))
                continue
        elif cursor.accept_word("ALTER", "TABLE"):
            cursor.accept_word("ONLY")
            table = _qualified_name(cursor)
            cursor.expect_word("ADD")
            raw = _table_constraint(cursor)
            cursor.expect_end()
            alters.append((table, raw, statement[0].pos))
            continue
        raise DdlParseError(f"unsupported statement starting with {statement[0].value!r}", statement[0].pos)
    for table_name, raw, _pos in alters:
        for position, table in enumerate(tables):
            if table.name == table_name:
                constraint = _finish_constraint(table_name, raw)
                tables[position] = dataclasses.replace(table, constraints=table.constraints + (constraint,))
                break
        else:
            raise SchemaValidationError(
                "unknown_constraint_column", f"ALTER TABLE targets unknown table {table_name!r}", table=table_name
            )
    return buildSchema(tables, indexes)


parse_ddl = parseDdl


# --------------------------------------------------------------------------- build & validate


def _check_duplicates(tables: Sequence[Table], indexes: Sequence[Index]) -> None:
    seen_tables: set[str] = set()
    for table in tables:
        if table.name in seen_tables:
            raise SchemaValidationError("duplicate_table", f"table {table.name!r} is defined more than once", table=table.name)
        seen_tables.add(table.name)
        if not table.columns:
            raise SchemaValidationError("empty_table", f"table {table.name!r} has no columns", table=table.name)
        seen_columns: set[str] = set()
        for column in table.columns:
            if column.name in seen_columns:
                raise SchemaValidationError(
                    "duplicate_column",
                    f"column {column.name!r} is defined more than once in table {table.name!r}",
                    table=table.name,
                    subject=column.name,
                )
            seen_columns.add(column.name)
        seen_constraints: set[str] = set()
        primary_keys = 0
        for constraint in table.constraints:
            if constraint.kind == PRIMARY_KEY:
                primary_keys += 1
                if primary_keys > 1:
                    raise SchemaValidationError(
                        "multiple_primary_keys", f"table {table.name!r} has more than one primary key", table=table.name
                    )
            if constraint.name in seen_constraints:
                raise SchemaValidationError(
                    "duplicate_constraint",
                    f"constraint {constraint.name!r} is defined more than once in table {table.name!r}",
                    table=table.name,
                    subject=constraint.name,
                )
            seen_constraints.add(constraint.name)
    seen_indexes: set[str] = set()
    for index in indexes:
        if index.name in seen_indexes:
            raise SchemaValidationError("duplicate_index", f"index {index.name!r} is defined more than once", subject=index.name)
        seen_indexes.add(index.name)


def _unique_column_sets(table: Table, indexes: Sequence[Index]) -> list[frozenset[str]]:
    sets = [frozenset(c.columns) for c in table.constraints if c.kind in (PRIMARY_KEY, UNIQUE)]
    for index in indexes:
        if index.table == table.name and index.unique and index.where is None and len(index.columns) == len(index.elements):
            sets.append(frozenset(index.columns))
    return sets


def _check_references(tables: Sequence[Table], indexes: Sequence[Index]) -> None:
    by_name = {table.name: table for table in tables}
    for table in tables:
        names = set(table.column_names)
        for constraint in table.constraints:
            for column in constraint.columns:
                if column not in names:
                    code = "invalid_foreign_key_column" if constraint.kind == FOREIGN_KEY else "unknown_constraint_column"
                    raise SchemaValidationError(
                        code,
                        f"constraint {constraint.name!r} on table {table.name!r} names unknown column {column!r}",
                        table=table.name,
                        subject=constraint.name,
                    )
            if constraint.kind != FOREIGN_KEY:
                continue
            target = by_name.get(constraint.ref_table or "")
            if target is None:
                raise SchemaValidationError(
                    "invalid_foreign_key_table",
                    f"foreign key {constraint.name!r} on table {table.name!r} references unknown table {constraint.ref_table!r}",
                    table=table.name,
                    subject=constraint.name,
                )
            target_names = set(target.column_names)
            for column in constraint.ref_columns:
                if column not in target_names:
                    raise SchemaValidationError(
                        "invalid_foreign_key_column",
                        f"foreign key {constraint.name!r} on table {table.name!r} references unknown column "
                        f"{target.name}.{column}",
                        table=table.name,
                        subject=constraint.name,
                    )
            if len(constraint.ref_columns) != len(constraint.columns):
                raise SchemaValidationError(
                    "invalid_foreign_key_arity",
                    f"foreign key {constraint.name!r} on table {table.name!r} maps {len(constraint.columns)} column(s) "
                    f"to {len(constraint.ref_columns)} referenced column(s)",
                    table=table.name,
                    subject=constraint.name,
                )
            if frozenset(constraint.ref_columns) not in _unique_column_sets(target, indexes):
                raise SchemaValidationError(
                    "invalid_foreign_key_target",
                    f"foreign key {constraint.name!r} on table {table.name!r} references "
                    f"{target.name}({', '.join(constraint.ref_columns)}), which is not a primary key or unique key",
                    table=table.name,
                    subject=constraint.name,
                )
    for index in indexes:
        table = by_name.get(index.table)
        if table is None:
            raise SchemaValidationError(
                "unknown_index_table", f"index {index.name!r} is on unknown table {index.table!r}", subject=index.name
            )
        for column in index.columns:
            if table.column(column) is None:
                raise SchemaValidationError(
                    "unknown_index_column",
                    f"index {index.name!r} names unknown column {table.name}.{column}",
                    table=table.name,
                    subject=index.name,
                )


def validateSchema(schema: Schema) -> Schema:
    """Raise :class:`SchemaValidationError` if ``schema`` is invalid; return it otherwise."""
    _check_duplicates(schema.tables, schema.indexes)
    for table in schema.tables:
        for constraint in table.foreign_keys:
            if not constraint.ref_columns:
                raise SchemaValidationError(
                    "invalid_foreign_key_column",
                    f"foreign key {constraint.name!r} on table {table.name!r} has no referenced columns",
                    table=table.name,
                    subject=constraint.name,
                )
    _check_references(schema.tables, schema.indexes)
    return schema


validate_schema = validateSchema


def _normalize_table(table: Table) -> Table:
    primary = table.primary_key
    pk_columns = set(primary.columns) if primary else set()
    columns = tuple(
        dataclasses.replace(c, data_type=normalizeType(c.data_type), nullable=c.nullable and c.name not in pk_columns)
        for c in table.columns
    )
    constraints = tuple(
        sorted(table.constraints, key=lambda c: (CONSTRAINT_KINDS.index(c.kind) if c.kind in CONSTRAINT_KINDS else 99, c.name))
    )
    return Table(table.name, columns, constraints)


def buildSchema(tables: Iterable[Table], indexes: Iterable[Index] = ()) -> Schema:
    """Normalize, validate and order tables and indexes into a :class:`Schema`."""
    table_list = list(tables)
    index_list = list(indexes)
    _check_duplicates(table_list, index_list)
    normalized = [_normalize_table(table) for table in table_list]
    by_name = {table.name: table for table in normalized}
    resolved: list[Table] = []
    for table in normalized:
        constraints = []
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY and not constraint.ref_columns:
                target = by_name.get(constraint.ref_table or "")
                if target is None:
                    raise SchemaValidationError(
                        "invalid_foreign_key_table",
                        f"foreign key {constraint.name!r} on table {table.name!r} references unknown table "
                        f"{constraint.ref_table!r}",
                        table=table.name,
                        subject=constraint.name,
                    )
                if target.primary_key is None:
                    raise SchemaValidationError(
                        "invalid_foreign_key_target",
                        f"foreign key {constraint.name!r} on table {table.name!r} omits referenced columns but "
                        f"{target.name!r} has no primary key",
                        table=table.name,
                        subject=constraint.name,
                    )
                constraint = dataclasses.replace(constraint, ref_columns=target.primary_key.columns)
            constraints.append(constraint)
        resolved.append(dataclasses.replace(table, constraints=tuple(constraints)))
    schema = Schema(
        tables=tuple(sorted(resolved, key=lambda t: t.name)),
        indexes=tuple(sorted(index_list, key=lambda i: i.name)),
    )
    return validateSchema(schema)


build_schema = buildSchema


# --------------------------------------------------------------------------- SQL rendering


def renderColumnDefinition(column: Column) -> str:
    parts = [quoteIdentifier(column.name), column.data_type]
    if column.default is not None:
        parts.append(f"DEFAULT {column.default}")
    if not column.nullable:
        parts.append("NOT NULL")
    return " ".join(parts)


def _column_list(columns: Iterable[str]) -> str:
    return ", ".join(quoteIdentifier(column) for column in columns)


def renderConstraint(constraint: Constraint) -> str:
    """Render a constraint as it appears after ``ADD`` or inside ``CREATE TABLE``."""
    head = f"CONSTRAINT {quoteIdentifier(constraint.name)} "
    if constraint.kind == PRIMARY_KEY:
        return head + f"PRIMARY KEY ({_column_list(constraint.columns)})"
    if constraint.kind == UNIQUE:
        return head + f"UNIQUE ({_column_list(constraint.columns)})"
    if constraint.kind == CHECK:
        return head + f"CHECK ({constraint.expression})"
    text = (
        head
        + f"FOREIGN KEY ({_column_list(constraint.columns)}) REFERENCES {quoteIdentifier(constraint.ref_table or '')} "
        + f"({_column_list(constraint.ref_columns)})"
    )
    if constraint.on_delete:
        text += f" ON DELETE {constraint.on_delete}"
    if constraint.on_update:
        text += f" ON UPDATE {constraint.on_update}"
    return text


def renderCreateTable(table: Table, *, include_foreign_keys: bool = True) -> str:
    items = [renderColumnDefinition(column) for column in table.columns]
    for constraint in table.constraints:
        if constraint.kind == FOREIGN_KEY and not include_foreign_keys:
            continue
        items.append(renderConstraint(constraint))
    return f"CREATE TABLE {quoteIdentifier(table.name)} (" + ", ".join(items) + ");"


def renderCreateIndex(index: Index) -> str:
    text = "CREATE UNIQUE INDEX " if index.unique else "CREATE INDEX "
    text += f"{quoteIdentifier(index.name)} ON {quoteIdentifier(index.table)}"
    if index.method:
        text += f" USING {index.method}"
    text += " (" + ", ".join(index.elements) + ")"
    if index.where:
        text += f" WHERE {index.where}"
    return text + ";"
