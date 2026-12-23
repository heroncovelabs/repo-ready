"""Structured DDL parser and normalized SQL schema model.

Pure standard library and purely static: SQL text is tokenised with a small
scanner and never executed.

:func:`parse_schema` reads a sequence of ``CREATE TABLE`` and ``CREATE
[UNIQUE] INDEX`` statements and returns a validated, normalized
:class:`Schema`.  Normalization makes two spellings of the same schema compare
equal:

- unquoted identifiers are folded to lower case, quoted identifiers
  (``"Name"``, ```Name```, ``[Name]``) keep their case;
- data types are upper-cased, whitespace-normalized and common aliases are
  canonicalized (``INT``/``INT4`` -> ``INTEGER``, ``BOOL`` -> ``BOOLEAN``,
  ``CHARACTER VARYING`` -> ``VARCHAR``, ``DECIMAL`` -> ``NUMERIC`` ...);
- inline column constraints (``PRIMARY KEY``, ``UNIQUE``, ``REFERENCES``,
  ``CHECK``) become table-level constraints;
- every constraint and index gets a name; unnamed ones receive a
  deterministic PostgreSQL-style name (``<table>_pkey``,
  ``<table>_<cols>_key``, ``<table>_<cols>_fkey``, ``<table>_<col>_check``,
  ``<table>_<cols>_idx``);
- primary-key columns are ``NOT NULL``;
- a foreign key without an explicit column list references the target
  table's primary key;
- tables, columns-independent constraint lists and indexes are sorted by
  name so the model is independent of statement order.

The parser fails closed: unsupported statements or clauses raise
:class:`DdlParseError`, and structural problems (duplicate table, column,
constraint or index names, unknown columns, foreign keys whose target table
or columns do not exist or are not a primary key/unique key) raise
:class:`SchemaValidationError`.  Both derive from :class:`SchemaModelError`,
itself a :class:`ValueError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any, Union

__all__ = [
    "CheckConstraint",
    "Column",
    "Constraint",
    "DdlParseError",
    "ForeignKey",
    "Index",
    "PrimaryKey",
    "Schema",
    "SchemaModelError",
    "SchemaValidationError",
    "Table",
    "UniqueConstraint",
    "build_schema",
    "normalize_type",
    "parse_schema",
    "quote_identifier",
    "render_column_definition",
    "render_constraint",
    "render_create_index",
    "render_create_table",
    "render_schema",
]


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class SchemaModelError(ValueError):
    """Base class for every error raised by this module."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class DdlParseError(SchemaModelError):
    """The DDL text could not be parsed or uses an unsupported construct."""

    def __init__(self, message: str, *, code: str = "parse_error") -> None:
        super().__init__(code, message)


class SchemaValidationError(SchemaModelError):
    """The schema is structurally invalid.

    ``code`` is one of :data:`VALIDATION_CODES`; ``table`` and ``name`` point
    at the offending object when known.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        table: str | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(code, message)
        self.table = table
        self.name = name


VALIDATION_CODES = frozenset(
    {
        "duplicate_table",
        "duplicate_column",
        "duplicate_constraint",
        "duplicate_index",
        "duplicate_column_reference",
        "empty_table",
        "unknown_column",
        "unknown_table",
        "multiple_primary_keys",
        "invalid_foreign_key",
    }
)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    """A normalized column definition (constraints live on the table)."""

    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None
    collation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "data_type": self.data_type,
            "nullable": self.nullable,
            "default": self.default,
            "collation": self.collation,
        }


@dataclass(frozen=True)
class PrimaryKey:
    name: str
    columns: tuple[str, ...]
    kind: str = field(default="primary_key", init=False)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "columns": list(self.columns)}


@dataclass(frozen=True)
class UniqueConstraint:
    name: str
    columns: tuple[str, ...]
    kind: str = field(default="unique", init=False)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "columns": list(self.columns)}


@dataclass(frozen=True)
class CheckConstraint:
    name: str
    expression: str
    kind: str = field(default="check", init=False)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "expression": self.expression}


@dataclass(frozen=True)
class ForeignKey:
    name: str
    columns: tuple[str, ...]
    ref_table: str
    ref_columns: tuple[str, ...] = ()
    on_delete: str = "NO ACTION"
    on_update: str = "NO ACTION"
    kind: str = field(default="foreign_key", init=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "columns": list(self.columns),
            "ref_table": self.ref_table,
            "ref_columns": list(self.ref_columns),
            "on_delete": self.on_delete,
            "on_update": self.on_update,
        }


Constraint = Union[PrimaryKey, UniqueConstraint, CheckConstraint, ForeignKey]


@dataclass(frozen=True)
class Table:
    """A normalized table: ordered columns plus name-sorted constraints."""

    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    def column(self, name: str) -> Column | None:
        for column in self.columns:
            if column.name == name:
                return column
        return None

    def constraint(self, name: str) -> Constraint | None:
        for constraint in self.constraints:
            if constraint.name == name:
                return constraint
        return None

    @property
    def primary_key(self) -> PrimaryKey | None:
        for constraint in self.constraints:
            if isinstance(constraint, PrimaryKey):
                return constraint
        return None

    @property
    def foreign_keys(self) -> tuple[ForeignKey, ...]:
        return tuple(c for c in self.constraints if isinstance(c, ForeignKey))

    @property
    def unique_constraints(self) -> tuple[UniqueConstraint, ...]:
        return tuple(c for c in self.constraints if isinstance(c, UniqueConstraint))

    @property
    def check_constraints(self) -> tuple[CheckConstraint, ...]:
        return tuple(c for c in self.constraints if isinstance(c, CheckConstraint))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "columns": [column.to_dict() for column in self.columns],
            "constraints": [constraint.to_dict() for constraint in self.constraints],
        }


@dataclass(frozen=True)
class Index:
    """A standalone index.  ``columns`` holds rendered key entries."""

    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False
    method: str | None = None
    where: str | None = None

    @property
    def column_names(self) -> tuple[str | None, ...]:
        """Plain column name of each key entry, ``None`` for expressions."""
        return tuple(_index_entry_column(entry) for entry in self.columns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "table": self.table,
            "columns": list(self.columns),
            "unique": self.unique,
            "method": self.method,
            "where": self.where,
        }


@dataclass(frozen=True)
class Schema:
    """A validated schema; build it with :func:`build_schema` or :func:`parse_schema`."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    @property
    def table_names(self) -> tuple[str, ...]:
        return tuple(table.name for table in self.tables)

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

    def indexes_for(self, table: str) -> tuple[Index, ...]:
        return tuple(index for index in self.indexes if index.table == table)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tables": [table.to_dict() for table in self.tables],
            "indexes": [index.to_dict() for index in self.indexes],
        }


# --------------------------------------------------------------------------
# Identifier and type normalization
# --------------------------------------------------------------------------

_SIMPLE_IDENT_RE = re.compile(r"^[a-z_][a-z0-9_$]*$")
_RESERVED = frozenset(
    {
        "all", "and", "as", "asc", "check", "column", "constraint", "create",
        "default", "desc", "distinct", "drop", "foreign", "from", "grant",
        "group", "having", "in", "index", "key", "limit", "not", "null", "on",
        "or", "order", "primary", "references", "select", "table", "to",
        "union", "unique", "user", "using", "where", "with",
    }
)


def quote_identifier(name: str) -> str:
    """Render one identifier part, quoting it only when needed."""
    if _SIMPLE_IDENT_RE.match(name) and name not in _RESERVED:
        return name
    return '"' + name.replace('"', '""') + '"'


def _render_name(name: str) -> str:
    return ".".join(quote_identifier(part) for part in name.split("."))


def _render_column_list(columns: Iterable[str]) -> str:
    return ", ".join(quote_identifier(column) for column in columns)


_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "DOUBLE": "DOUBLE PRECISION",
    "DECIMAL": "NUMERIC",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
    "TIMESTAMP WITHOUT TIME ZONE": "TIMESTAMP",
    "TIMESTAMPTZ": "TIMESTAMP WITH TIME ZONE",
    "SERIAL4": "SERIAL",
    "SERIAL8": "BIGSERIAL",
}

_TYPE_RE = re.compile(
    r"^(?P<base>[A-Z_][A-Z0-9_]*(?: [A-Z_][A-Z0-9_]*)*)"
    r"(?:\((?P<args>[^()]*)\))?(?: (?P<suffix>[A-Z_][A-Z0-9_ ]*))?$"
)


def normalize_type(text: str) -> str:
    """Return the canonical spelling of an SQL data type."""
    compact = re.sub(r"\s+", " ", text.strip().upper())
    compact = re.sub(r"\s*\(\s*", "(", compact)
    compact = re.sub(r"\s*\)", ")", compact)
    compact = re.sub(r"\s*,\s*", ",", compact)
    match = _TYPE_RE.match(compact)
    if not match:
        return compact
    base = _TYPE_ALIASES.get(match.group("base"), match.group("base"))
    args = match.group("args")
    suffix = (match.group("suffix") or "").strip()
    if base == "TIMESTAMP" and suffix == "WITHOUT TIME ZONE":
        suffix = ""
    rendered = base
    if args is not None:
        rendered += f"({args})"
    if suffix:
        rendered += f" {suffix}"
    return rendered


_MULTIWORD_TYPES = frozenset(
    {
        "DOUBLE PRECISION",
        "BIT VARYING",
        "TIMESTAMP WITH TIME ZONE",
        "TIME WITH TIME ZONE",
        "TIME WITHOUT TIME ZONE",
    }
)
_TYPE_SUFFIXES = frozenset({"WITH TIME ZONE", "WITHOUT TIME ZONE"})


def _is_supported_type(data_type: str) -> bool:
    match = _TYPE_RE.match(data_type)
    if not match:
        return False
    base = match.group("base")
    if " " in base and base not in _MULTIWORD_TYPES:
        return False
    suffix = match.group("suffix")
    return suffix is None or suffix.strip() in _TYPE_SUFFIXES


_INDEX_ENTRY_RE = re.compile(
    r'^(?P<col>[a-z_][a-z0-9_$]*|"(?:[^"]|"")+")'
    r"(?: (?:ASC|DESC))?(?: NULLS (?:FIRST|LAST))?$"
)


def _index_entry_column(entry: str) -> str | None:
    match = _INDEX_ENTRY_RE.match(entry)
    if not match:
        return None
    col = match.group("col")
    if col.startswith('"'):
        return col[1:-1].replace('""', '"')
    return col


# --------------------------------------------------------------------------
# Tokenizer
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # word, qident, string, number, punct, op
    value: str  # normalized value (identifiers folded), raw text for others
    line: int

    def is_kw(self, *words: str) -> bool:
        return self.kind == "word" and self.value.upper() in words


_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<line_comment>--[^\n]*)
  | (?P<block_comment>/\*.*?\*/)
  | (?P<string>'(?:[^']|'')*')
  | (?P<dq>"(?:[^"]|"")*")
  | (?P<bq>`[^`]*`)
  | (?P<br>\[[^\]]*\])
  | (?P<number>\d+(?:\.\d+)?)
  | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
  | (?P<punct>[(),;.])
  | (?P<op>::|<=|>=|<>|!=|\|\||[-+*/%<>=!:|&^~])
    """,
    re.VERBOSE | re.DOTALL,
)


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    line = 1
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if not match:
            if text.startswith("/*", pos):
                raise DdlParseError(f"unterminated block comment on line {line}")
            if text[pos] in "'\"`[":
                raise DdlParseError(f"unterminated quoted text on line {line}")
            raise DdlParseError(f"unexpected character {text[pos]!r} on line {line}")
        kind = match.lastgroup or ""
        raw = match.group(0)
        if kind == "word":
            tokens.append(_Token("word", raw.lower(), line))
        elif kind in ("dq", "bq", "br"):
            inner = raw[1:-1]
            if kind == "dq":
                inner = inner.replace('""', '"')
            if not inner:
                raise DdlParseError(f"empty quoted identifier on line {line}")
            if "." in inner:
                raise DdlParseError(
                    f"quoted identifier containing '.' is not supported on line {line}"
                )
            tokens.append(_Token("qident", inner, line))
        elif kind in ("string", "number", "punct", "op"):
            tokens.append(_Token(kind, raw, line))
        line += raw.count("\n")
        pos = match.end()
    return tokens


_EXPRESSION_KEYWORDS = frozenset(
    {
        "AND", "OR", "NOT", "NULL", "TRUE", "FALSE", "IS", "IN", "BETWEEN",
        "LIKE", "ILIKE", "CASE", "WHEN", "THEN", "ELSE", "END", "CAST", "AS",
        "CURRENT_TIMESTAMP", "CURRENT_DATE", "CURRENT_TIME", "LOCALTIMESTAMP",
        "ASC", "DESC", "NULLS", "FIRST", "LAST", "DISTINCT", "INTERVAL",
    }
)


def _token_text(token: _Token) -> str:
    if token.kind == "word":
        upper = token.value.upper()
        return upper if upper in _EXPRESSION_KEYWORDS else quote_identifier(token.value)
    if token.kind == "qident":
        return quote_identifier(token.value)
    return token.value


def _is_expression_keyword(token: _Token) -> bool:
    return token.kind == "word" and token.value.upper() in _EXPRESSION_KEYWORDS


def _render_tokens(tokens: list[_Token]) -> str:
    """Render tokens with canonical spacing."""
    out: list[str] = []
    prev: _Token | None = None
    prev_unary = False
    for token in tokens:
        unary = token.kind == "op" and token.value in ("-", "+") and (
            prev is None
            or prev.kind == "op"
            or (prev.kind == "punct" and prev.value in "(,")
            or _is_expression_keyword(prev)
        )
        if prev is not None and not _no_space(prev, token, prev_unary):
            out.append(" ")
        out.append(_token_text(token))
        prev = token
        prev_unary = unary
    return "".join(out)


def _no_space(prev: _Token, token: _Token, prev_unary: bool) -> bool:
    if prev_unary:
        return True
    if prev.kind == "punct" and prev.value in "(.":
        return True
    if token.kind == "punct" and token.value in "),.":
        return True
    if (
        token.kind == "punct"
        and token.value == "("
        and prev.kind in ("word", "qident")
        and not _is_expression_keyword(prev)
    ):
        return True
    return (token.kind == "op" and token.value == "::") or (
        prev.kind == "op" and prev.value == "::"
    )


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------


class _Stream:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> _Token | None:
        index = self.pos + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def at_end(self) -> bool:
        return self.pos >= len(self.tokens)

    def next(self) -> _Token:
        token = self.peek()
        if token is None:
            last = self.tokens[-1].line if self.tokens else 1
            raise DdlParseError(f"unexpected end of statement on line {last}")
        self.pos += 1
        return token

    def accept_kw(self, *words: str) -> bool:
        token = self.peek()
        if token is not None and token.is_kw(*words):
            self.pos += 1
            return True
        return False

    def accept_seq(self, *words: str) -> bool:
        for offset, word in enumerate(words):
            token = self.peek(offset)
            if token is None or not token.is_kw(word):
                return False
        self.pos += len(words)
        return True

    def expect_kw(self, *words: str) -> str:
        token = self.next()
        if not token.is_kw(*words):
            raise DdlParseError(
                f"expected {' or '.join(words)} on line {token.line}, got {_token_text(token)!r}"
            )
        return token.value.upper()

    def accept_punct(self, value: str) -> bool:
        token = self.peek()
        if token is not None and token.kind == "punct" and token.value == value:
            self.pos += 1
            return True
        return False

    def expect_punct(self, value: str) -> None:
        token = self.next()
        if not (token.kind == "punct" and token.value == value):
            raise DdlParseError(
                f"expected {value!r} on line {token.line}, got {_token_text(token)!r}"
            )

    def identifier(self) -> str:
        token = self.next()
        if token.kind not in ("word", "qident"):
            raise DdlParseError(
                f"expected an identifier on line {token.line}, got {_token_text(token)!r}"
            )
        return token.value

    def qualified_name(self) -> str:
        parts = [self.identifier()]
        while self.accept_punct("."):
            parts.append(self.identifier())
        return ".".join(parts)

    def paren_group(self) -> list[_Token]:
        """Consume ``( ... )`` and return the inner tokens."""
        self.expect_punct("(")
        depth = 1
        inner: list[_Token] = []
        while True:
            token = self.next()
            if token.kind == "punct" and token.value == "(":
                depth += 1
            elif token.kind == "punct" and token.value == ")":
                depth -= 1
                if depth == 0:
                    return inner
            inner.append(token)

    def identifier_list(self) -> tuple[str, ...]:
        inner = self.paren_group()
        names: list[str] = []
        for part in _split_commas(inner):
            if len(part) != 1 or part[0].kind not in ("word", "qident"):
                line = part[0].line if part else (inner[0].line if inner else 0)
                raise DdlParseError(f"expected a plain column list on line {line}")
            names.append(part[0].value)
        if not names:
            raise DdlParseError("empty column list")
        return tuple(names)


def _split_commas(tokens: list[_Token]) -> list[list[_Token]]:
    parts: list[list[_Token]] = [[]]
    depth = 0
    for token in tokens:
        if token.kind == "punct" and token.value == "(":
            depth += 1
        elif token.kind == "punct" and token.value == ")":
            depth -= 1
        if depth == 0 and token.kind == "punct" and token.value == ",":
            parts.append([])
            continue
        parts[-1].append(token)
    if parts == [[]]:
        return []
    for part in parts:
        if not part:
            raise DdlParseError("empty element in a comma-separated list")
    return parts


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = [[]]
    for token in tokens:
        if token.kind == "punct" and token.value == ";":
            statements.append([])
        else:
            statements[-1].append(token)
    return [statement for statement in statements if statement]


_COLUMN_CLAUSE_START = frozenset(
    {"NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK", "CONSTRAINT", "COLLATE"}
)
_FK_ACTIONS = (
    ("CASCADE",),
    ("RESTRICT",),
    ("NO", "ACTION"),
    ("SET", "NULL"),
    ("SET", "DEFAULT"),
)


@dataclass
class _RawConstraint:
    kind: str
    name: str | None
    columns: tuple[str, ...] = ()
    expression: str = ""
    ref_table: str = ""
    ref_columns: tuple[str, ...] = ()
    on_delete: str = "NO ACTION"
    on_update: str = "NO ACTION"
    column_scope: str | None = None  # column name for inline constraints


def _parse_references(stream: _Stream, raw: _RawConstraint) -> None:
    raw.ref_table = stream.qualified_name()
    next_token = stream.peek()
    if next_token is not None and next_token.kind == "punct" and next_token.value == "(":
        raw.ref_columns = stream.identifier_list()
    while True:
        if stream.accept_seq("ON", "DELETE"):
            raw.on_delete = _parse_fk_action(stream)
        elif stream.accept_seq("ON", "UPDATE"):
            raw.on_update = _parse_fk_action(stream)
        else:
            break


def _parse_fk_action(stream: _Stream) -> str:
    for words in _FK_ACTIONS:
        if stream.accept_seq(*words):
            return " ".join(words)
    token = stream.next()
    raise DdlParseError(f"unsupported foreign key action on line {token.line}")


def _parse_constraint_body(stream: _Stream, name: str | None) -> _RawConstraint:
    """Parse a table-level constraint after the optional CONSTRAINT name."""
    if stream.accept_seq("PRIMARY", "KEY"):
        return _RawConstraint("primary_key", name, columns=stream.identifier_list())
    if stream.accept_kw("UNIQUE"):
        stream.accept_kw("KEY")
        return _RawConstraint("unique", name, columns=stream.identifier_list())
    if stream.accept_seq("FOREIGN", "KEY"):
        raw = _RawConstraint("foreign_key", name, columns=stream.identifier_list())
        stream.expect_kw("REFERENCES")
        _parse_references(stream, raw)
        return raw
    if stream.accept_kw("CHECK"):
        return _RawConstraint("check", name, expression=_render_tokens(stream.paren_group()))
    token = stream.next()
    raise DdlParseError(
        f"unsupported table constraint on line {token.line}: {_token_text(token)!r}"
    )


def _parse_column(
    tokens: list[_Token], constraints: list[_RawConstraint]
) -> Column:
    stream = _Stream(tokens)
    name = stream.identifier()
    type_tokens: list[_Token] = []
    while not stream.at_end():
        token = stream.peek()
        assert token is not None
        if token.kind == "word" and token.value.upper() in _COLUMN_CLAUSE_START:
            break
        if token.kind == "punct" and token.value == "(":
            group = stream.paren_group()
            type_tokens.append(_Token("punct", "(", token.line))
            type_tokens.extend(group)
            type_tokens.append(_Token("punct", ")", token.line))
            continue
        type_tokens.append(stream.next())
    if not type_tokens:
        raise DdlParseError(f"column {name!r} has no data type on line {tokens[0].line}")
    for token in type_tokens:
        if token.kind not in ("word", "number", "punct"):
            raise DdlParseError(f"invalid data type for column {name!r} on line {token.line}")
    data_type = normalize_type(
        " ".join(t.value.upper() if t.kind == "word" else t.value for t in type_tokens)
    )
    if not _is_supported_type(data_type):
        raise DdlParseError(
            f"unsupported data type or clause for column {name!r} on line {tokens[0].line}: "
            f"{data_type!r}"
        )
    nullable = True
    default: str | None = None
    collation: str | None = None
    while not stream.at_end():
        constraint_name: str | None = None
        if stream.accept_kw("CONSTRAINT"):
            constraint_name = stream.identifier()
        if constraint_name is None and stream.accept_seq("NOT", "NULL"):
            nullable = False
        elif constraint_name is None and stream.accept_kw("NULL"):
            nullable = True
        elif constraint_name is None and stream.accept_kw("DEFAULT"):
            expr: list[_Token] = []
            while not stream.at_end():
                token = stream.peek()
                assert token is not None
                if token.kind == "word" and token.value.upper() in _COLUMN_CLAUSE_START:
                    break
                if token.kind == "punct" and token.value == "(":
                    line = token.line
                    group = stream.paren_group()
                    expr.append(_Token("punct", "(", line))
                    expr.extend(group)
                    expr.append(_Token("punct", ")", line))
                    continue
                expr.append(stream.next())
            if not expr:
                raise DdlParseError(f"column {name!r} has an empty DEFAULT")
            default = _render_tokens(expr)
        elif constraint_name is None and stream.accept_kw("COLLATE"):
            collation = stream.identifier()
        elif stream.accept_seq("PRIMARY", "KEY"):
            stream.accept_kw("ASC", "DESC")
            constraints.append(
                _RawConstraint("primary_key", constraint_name, columns=(name,), column_scope=name)
            )
        elif stream.accept_kw("UNIQUE"):
            constraints.append(
                _RawConstraint("unique", constraint_name, columns=(name,), column_scope=name)
            )
        elif stream.accept_kw("REFERENCES"):
            raw = _RawConstraint("foreign_key", constraint_name, columns=(name,), column_scope=name)
            _parse_references(stream, raw)
            constraints.append(raw)
        elif stream.accept_kw("CHECK"):
            constraints.append(
                _RawConstraint(
                    "check",
                    constraint_name,
                    expression=_render_tokens(stream.paren_group()),
                    column_scope=name,
                )
            )
        else:
            token = stream.next()
            raise DdlParseError(
                f"unsupported clause for column {name!r} on line {token.line}: "
                f"{_token_text(token)!r}"
            )
    return Column(name=name, data_type=data_type, nullable=nullable, default=default, collation=collation)


def _auto_name(table: str, raw: _RawConstraint) -> str:
    base = table.split(".")[-1]
    if raw.kind == "primary_key":
        return f"{base}_pkey"
    if raw.kind == "unique":
        return f"{base}_{'_'.join(raw.columns)}_key"
    if raw.kind == "foreign_key":
        return f"{base}_{'_'.join(raw.columns)}_fkey"
    if raw.column_scope:
        return f"{base}_{raw.column_scope}_check"
    return f"{base}_check"


def _parse_create_table(stream: _Stream) -> Table:
    stream.accept_seq("IF", "NOT", "EXISTS")
    name = stream.qualified_name()
    body = stream.paren_group()
    if not stream.at_end():
        token = stream.next()
        raise DdlParseError(
            f"unsupported table option after CREATE TABLE {name!r} on line {token.line}"
        )
    columns: list[Column] = []
    raw_constraints: list[_RawConstraint] = []
    for element in _split_commas(body):
        head = element[0]
        if head.is_kw("CONSTRAINT"):
            inner = _Stream(element)
            inner.next()
            constraint_name = inner.identifier()
            raw_constraints.append(_parse_constraint_body(inner, constraint_name))
            _expect_end(inner)
        elif head.is_kw("PRIMARY", "UNIQUE", "FOREIGN", "CHECK"):
            inner = _Stream(element)
            raw_constraints.append(_parse_constraint_body(inner, None))
            _expect_end(inner)
        else:
            columns.append(_parse_column(element, raw_constraints))
    explicit = {raw.name for raw in raw_constraints if raw.name is not None}
    taken = set(explicit)
    constraints: list[Constraint] = []
    for raw in raw_constraints:
        constraint_name = raw.name
        if constraint_name is None:
            candidate = _auto_name(name, raw)
            stem, counter = candidate, 0
            while candidate in taken:
                counter += 1
                candidate = f"{stem}{counter}"
            constraint_name = candidate
            taken.add(candidate)
        constraints.append(_make_constraint(raw, constraint_name))
    return Table(name=name, columns=tuple(columns), constraints=tuple(constraints))


def _make_constraint(raw: _RawConstraint, name: str) -> Constraint:
    if raw.kind == "primary_key":
        return PrimaryKey(name, raw.columns)
    if raw.kind == "unique":
        return UniqueConstraint(name, raw.columns)
    if raw.kind == "check":
        return CheckConstraint(name, raw.expression)
    return ForeignKey(
        name,
        raw.columns,
        raw.ref_table,
        raw.ref_columns,
        on_delete=raw.on_delete,
        on_update=raw.on_update,
    )


def _expect_end(stream: _Stream) -> None:
    if not stream.at_end():
        token = stream.next()
        raise DdlParseError(f"unexpected {_token_text(token)!r} on line {token.line}")


def _parse_create_index(stream: _Stream, unique: bool) -> Index:
    stream.accept_kw("CONCURRENTLY")
    stream.accept_seq("IF", "NOT", "EXISTS")
    name: str | None = None
    if not stream.accept_kw("ON"):
        name = stream.qualified_name()
        stream.expect_kw("ON")
    table = stream.qualified_name()
    method: str | None = None
    if stream.accept_kw("USING"):
        method = stream.identifier().lower()
    entries = tuple(_render_tokens(part) for part in _split_commas(stream.paren_group()))
    if not entries:
        raise DdlParseError(f"index on {table!r} has no key columns")
    where: str | None = None
    if stream.accept_kw("WHERE"):
        rest = stream.tokens[stream.pos:]
        if not rest:
            raise DdlParseError(f"index on {table!r} has an empty WHERE clause")
        where = _render_tokens(rest)
        stream.pos = len(stream.tokens)
    _expect_end(stream)
    if name is None:
        cols = [_index_entry_column(entry) or "expr" for entry in entries]
        name = f"{table.split('.')[-1]}_{'_'.join(cols)}_idx"
    return Index(name=name, table=table, columns=entries, unique=unique, method=method, where=where)


def parse_schema(ddl: str) -> Schema:
    """Parse DDL text into a validated, normalized :class:`Schema`.

    Supports ``CREATE TABLE`` and ``CREATE [UNIQUE] INDEX``; anything else
    raises :class:`DdlParseError`.  Structural problems raise
    :class:`SchemaValidationError`.
    """
    if not isinstance(ddl, str):
        raise TypeError("ddl must be a string")
    tables: list[Table] = []
    indexes: list[Index] = []
    for statement in _split_statements(_tokenize(ddl)):
        stream = _Stream(statement)
        first = stream.next()
        if not first.is_kw("CREATE"):
            raise DdlParseError(
                f"unsupported statement on line {first.line}: only CREATE TABLE and "
                "CREATE INDEX are accepted"
            )
        if stream.accept_kw("TABLE"):
            tables.append(_parse_create_table(stream))
        elif stream.accept_seq("UNIQUE", "INDEX"):
            indexes.append(_parse_create_index(stream, True))
        elif stream.accept_kw("INDEX"):
            indexes.append(_parse_create_index(stream, False))
        else:
            raise DdlParseError(
                f"unsupported statement on line {first.line}: only CREATE TABLE and "
                "CREATE INDEX are accepted"
            )
    return build_schema(tables, indexes)


# --------------------------------------------------------------------------
# Validation and normalization
# --------------------------------------------------------------------------


def _check_column_refs(
    table: Table, columns: tuple[str, ...], what: str, known: set[str]
) -> None:
    if not columns:
        raise SchemaValidationError(
            "unknown_column", f"{what} on table {table.name!r} lists no columns", table=table.name
        )
    seen: set[str] = set()
    for column in columns:
        if column in seen:
            raise SchemaValidationError(
                "duplicate_column_reference",
                f"{what} on table {table.name!r} lists column {column!r} twice",
                table=table.name,
                name=column,
            )
        seen.add(column)
        if column not in known:
            raise SchemaValidationError(
                "unknown_column",
                f"{what} on table {table.name!r} references unknown column {column!r}",
                table=table.name,
                name=column,
            )


def build_schema(tables: Iterable[Table], indexes: Iterable[Index] = ()) -> Schema:
    """Validate and normalize tables and indexes into a :class:`Schema`.

    Raises :class:`SchemaValidationError` on duplicate names, unknown columns
    or invalid foreign-key targets.
    """
    by_name: dict[str, Table] = {}
    for table in tables:
        if not isinstance(table, Table):
            raise TypeError("tables must contain Table instances")
        if table.name in by_name:
            raise SchemaValidationError(
                "duplicate_table", f"table {table.name!r} is defined more than once",
                table=table.name, name=table.name,
            )
        if not table.columns:
            raise SchemaValidationError(
                "empty_table", f"table {table.name!r} has no columns", table=table.name
            )
        seen_columns: set[str] = set()
        for column in table.columns:
            if column.name in seen_columns:
                raise SchemaValidationError(
                    "duplicate_column",
                    f"column {column.name!r} is defined more than once in table {table.name!r}",
                    table=table.name,
                    name=column.name,
                )
            seen_columns.add(column.name)
        seen_constraints: set[str] = set()
        primary_keys = 0
        for constraint in table.constraints:
            if constraint.name in seen_constraints:
                raise SchemaValidationError(
                    "duplicate_constraint",
                    f"constraint {constraint.name!r} is defined more than once in table "
                    f"{table.name!r}",
                    table=table.name,
                    name=constraint.name,
                )
            seen_constraints.add(constraint.name)
            if isinstance(constraint, PrimaryKey):
                primary_keys += 1
            if isinstance(constraint, (PrimaryKey, UniqueConstraint, ForeignKey)):
                _check_column_refs(
                    table, constraint.columns, f"constraint {constraint.name!r}", seen_columns
                )
        if primary_keys > 1:
            raise SchemaValidationError(
                "multiple_primary_keys",
                f"table {table.name!r} declares more than one primary key",
                table=table.name,
            )
        by_name[table.name] = table

    normalized: dict[str, Table] = {}
    for name, table in by_name.items():
        pk = table.primary_key
        pk_columns = set(pk.columns) if pk else set()
        columns = tuple(
            replace(column, nullable=False) if column.name in pk_columns else column
            for column in table.columns
        )
        constraints: list[Constraint] = []
        for constraint in table.constraints:
            if isinstance(constraint, ForeignKey):
                constraint = _resolve_foreign_key(table, constraint, by_name)
            constraints.append(constraint)
        constraints.sort(key=lambda c: c.name)
        normalized[name] = Table(name=name, columns=columns, constraints=tuple(constraints))

    index_by_name: dict[str, Index] = {}
    for index in indexes:
        if not isinstance(index, Index):
            raise TypeError("indexes must contain Index instances")
        if index.name in index_by_name:
            raise SchemaValidationError(
                "duplicate_index", f"index {index.name!r} is defined more than once",
                table=index.table, name=index.name,
            )
        table = normalized.get(index.table)
        if table is None:
            raise SchemaValidationError(
                "unknown_table",
                f"index {index.name!r} references unknown table {index.table!r}",
                table=index.table,
                name=index.name,
            )
        if not index.columns:
            raise SchemaValidationError(
                "unknown_column", f"index {index.name!r} lists no columns",
                table=index.table, name=index.name,
            )
        known = set(table.column_names)
        plain = [column for column in index.column_names if column is not None]
        if len(plain) != len(set(plain)):
            raise SchemaValidationError(
                "duplicate_column_reference",
                f"index {index.name!r} lists a column more than once",
                table=index.table,
                name=index.name,
            )
        for column in plain:
            if column not in known:
                raise SchemaValidationError(
                    "unknown_column",
                    f"index {index.name!r} references unknown column {column!r} of table "
                    f"{index.table!r}",
                    table=index.table,
                    name=column,
                )
        index_by_name[index.name] = index

    return Schema(
        tables=tuple(normalized[name] for name in sorted(normalized)),
        indexes=tuple(index_by_name[name] for name in sorted(index_by_name)),
    )


def _resolve_foreign_key(table: Table, fk: ForeignKey, tables: dict[str, Table]) -> ForeignKey:
    target = tables.get(fk.ref_table)
    if target is None:
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"foreign key {fk.name!r} on table {table.name!r} references unknown table "
            f"{fk.ref_table!r}",
            table=table.name,
            name=fk.name,
        )
    ref_columns = fk.ref_columns
    if not ref_columns:
        if target.primary_key is None:
            raise SchemaValidationError(
                "invalid_foreign_key",
                f"foreign key {fk.name!r} on table {table.name!r} omits referenced columns "
                f"but table {fk.ref_table!r} has no primary key",
                table=table.name,
                name=fk.name,
            )
        ref_columns = target.primary_key.columns
    target_columns = set(target.column_names)
    for column in ref_columns:
        if column not in target_columns:
            raise SchemaValidationError(
                "invalid_foreign_key",
                f"foreign key {fk.name!r} on table {table.name!r} references unknown column "
                f"{column!r} of table {fk.ref_table!r}",
                table=table.name,
                name=fk.name,
            )
    if len(ref_columns) != len(fk.columns):
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"foreign key {fk.name!r} on table {table.name!r} has {len(fk.columns)} column(s) "
            f"but references {len(ref_columns)}",
            table=table.name,
            name=fk.name,
        )
    keys = {
        frozenset(c.columns)
        for c in target.constraints
        if isinstance(c, (PrimaryKey, UniqueConstraint))
    }
    if frozenset(ref_columns) not in keys:
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"foreign key {fk.name!r} on table {table.name!r} must reference a primary key or "
            f"unique constraint of table {fk.ref_table!r}",
            table=table.name,
            name=fk.name,
        )
    return replace(fk, ref_columns=tuple(ref_columns))


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def render_column_definition(column: Column) -> str:
    """Render ``name TYPE [COLLATE c] [DEFAULT expr] [NOT NULL]``."""
    parts = [quote_identifier(column.name), column.data_type]
    if column.collation:
        parts.append(f"COLLATE {quote_identifier(column.collation)}")
    if column.default is not None:
        parts.append(f"DEFAULT {column.default}")
    if not column.nullable:
        parts.append("NOT NULL")
    return " ".join(parts)


def render_constraint(constraint: Constraint) -> str:
    """Render ``CONSTRAINT name <definition>``."""
    prefix = f"CONSTRAINT {quote_identifier(constraint.name)} "
    if isinstance(constraint, PrimaryKey):
        return prefix + f"PRIMARY KEY ({_render_column_list(constraint.columns)})"
    if isinstance(constraint, UniqueConstraint):
        return prefix + f"UNIQUE ({_render_column_list(constraint.columns)})"
    if isinstance(constraint, CheckConstraint):
        return prefix + f"CHECK ({constraint.expression})"
    text = (
        prefix
        + f"FOREIGN KEY ({_render_column_list(constraint.columns)}) REFERENCES "
        + f"{_render_name(constraint.ref_table)} ({_render_column_list(constraint.ref_columns)})"
    )
    if constraint.on_delete != "NO ACTION":
        text += f" ON DELETE {constraint.on_delete}"
    if constraint.on_update != "NO ACTION":
        text += f" ON UPDATE {constraint.on_update}"
    return text


def render_create_table(table: Table, *, include_foreign_keys: bool = True) -> str:
    """Render a ``CREATE TABLE`` statement (terminated by ``;``)."""
    lines = [render_column_definition(column) for column in table.columns]
    lines.extend(
        render_constraint(constraint)
        for constraint in table.constraints
        if include_foreign_keys or not isinstance(constraint, ForeignKey)
    )
    body = ",\n  ".join(lines)
    return f"CREATE TABLE {_render_name(table.name)} (\n  {body}\n);"


def render_create_index(index: Index) -> str:
    """Render a ``CREATE [UNIQUE] INDEX`` statement (terminated by ``;``)."""
    text = "CREATE UNIQUE INDEX " if index.unique else "CREATE INDEX "
    text += f"{_render_name(index.name)} ON {_render_name(index.table)}"
    if index.method:
        text += f" USING {index.method}"
    text += f" ({', '.join(index.columns)})"
    if index.where:
        text += f" WHERE {index.where}"
    return text + ";"


def render_schema(schema: Schema) -> str:
    """Render the whole schema as canonical DDL; re-parsing yields an equal schema."""
    statements = [render_create_table(table) for table in schema.tables]
    statements.extend(render_create_index(index) for index in schema.indexes)
    return "\n\n".join(statements) + ("\n" if statements else "")
