"""Structured DDL parser and normalized SQL schema model.

Pure standard library.  SQL text is tokenised with a small scanner and never
executed.

:func:`parse_schema` turns a DDL script made of ``CREATE TABLE`` and
``CREATE [UNIQUE] INDEX`` statements into an immutable, normalized
:class:`Schema`:

- unquoted identifiers are folded to lower case; quoted identifiers
  (``"Name"``, ```Name```, ``[Name]``) keep their spelling;
- type names are upper-cased, whitespace is collapsed and common aliases are
  folded (``INT``/``INT4`` -> ``INTEGER``, ``CHARACTER VARYING`` ->
  ``VARCHAR``, ``DECIMAL`` -> ``NUMERIC``, ``BOOL`` -> ``BOOLEAN`` ...);
- inline column constraints (``PRIMARY KEY``, ``UNIQUE``, ``REFERENCES``,
  ``CHECK``) become table-level :class:`Constraint` objects with
  deterministic default names (``<table>_pkey``, ``<table>_<cols>_key``,
  ``<table>_<cols>_fkey``, ``<table>_<col>_check``, ``<table>_check<n>``);
- primary-key columns are always ``NOT NULL``;
- a foreign key without explicit referenced columns targets the referenced
  table's primary key.

Every schema built by :func:`parse_schema` or :func:`build_schema` is
validated and fails closed with :class:`SchemaValidationError` (codes in
:data:`VALIDATION_CODES`) on duplicate tables, columns, indexes or constraint
names, on indexes/constraints naming unknown columns, and on foreign keys whose
target table or columns do not exist or are not a primary key / unique key.
Syntax the parser does not understand raises :class:`DdlParseError` instead of
being silently skipped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Iterable

__all__ = [
    "CHECK",
    "FOREIGN_KEY",
    "PRIMARY_KEY",
    "UNIQUE",
    "CONSTRAINT_KINDS",
    "VALIDATION_CODES",
    "Column",
    "Constraint",
    "DdlParseError",
    "Index",
    "Schema",
    "SchemaError",
    "SchemaValidationError",
    "Table",
    "build_schema",
    "normalize_type",
    "parse_schema",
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

VALIDATION_CODES = (
    "duplicate_table",
    "duplicate_column",
    "duplicate_index",
    "duplicate_constraint",
    "empty_table",
    "multiple_primary_keys",
    "unknown_table",
    "unknown_column",
    "invalid_foreign_key",
)


class SchemaError(ValueError):
    """Base class of every error raised by this module."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class DdlParseError(SchemaError):
    """The DDL text uses syntax the parser does not support."""

    def __init__(self, message: str, *, code: str = "parse_error", statement: int | None = None) -> None:
        super().__init__(code, message)
        self.statement = statement


class SchemaValidationError(SchemaError):
    """The schema is structurally invalid; raised instead of planning on bad input."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        table: str | None = None,
        column: str | None = None,
        name: str | None = None,
    ) -> None:
        if code not in VALIDATION_CODES:
            raise ValueError(f"unknown validation code: {code!r}")
        super().__init__(code, message)
        self.table = table
        self.column = column
        self.name = name


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    nullable: bool = True
    default: str | None = None

    def to_dict(self) -> dict:
        return {"name": self.name, "type": self.type, "nullable": self.nullable, "default": self.default}


@dataclass(frozen=True)
class Constraint:
    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "columns": list(self.columns),
            "ref_table": self.ref_table,
            "ref_columns": list(self.ref_columns),
            "on_delete": self.on_delete,
            "on_update": self.on_update,
            "expression": self.expression,
        }


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False
    descending: tuple[bool, ...] = ()
    where: str | None = None

    def __post_init__(self) -> None:
        if not self.descending:
            object.__setattr__(self, "descending", tuple(False for _ in self.columns))
        if len(self.descending) != len(self.columns):
            raise ValueError("descending must have one flag per index column")

    def definition(self) -> tuple:
        """Everything except the name: two indexes with equal definitions are interchangeable."""
        return (self.table, self.columns, self.descending, self.unique, self.where)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "table": self.table,
            "columns": list(self.columns),
            "unique": self.unique,
            "descending": list(self.descending),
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

    def constraint(self, name: str) -> Constraint | None:
        for constraint in self.constraints:
            if constraint.name == name:
                return constraint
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

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "columns": [column.to_dict() for column in self.columns],
            "constraints": [constraint.to_dict() for constraint in self.constraints],
        }


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()
    _table_map: dict = field(default=None, init=False, repr=False, compare=False, hash=False)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        object.__setattr__(self, "_table_map", {table.name: table for table in self.tables})

    def table(self, name: str) -> Table | None:
        return self._table_map.get(name)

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

    def to_dict(self) -> dict:
        return {
            "tables": [table.to_dict() for table in self.tables],
            "indexes": [index.to_dict() for index in self.indexes],
        }


# --------------------------------------------------------------------------
# Identifier and type normalisation / rendering
# --------------------------------------------------------------------------

_SIMPLE_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")
_RESERVED = frozenset(
    """
    all and as asc by check column constraint create default delete desc distinct drop
    foreign from group having in index insert into is key like not null on or order
    primary references select table to unique update user using values where with
    """.split()
)


def quote_identifier(name: str) -> str:
    """Render an identifier, quoting it only when it is not a plain lower-case name."""
    if _SIMPLE_IDENT.match(name) and name not in _RESERVED:
        return name
    return '"' + name.replace('"', '""') + '"'


_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT8": "BIGINT",
    "INT2": "SMALLINT",
    "SERIAL4": "SERIAL",
    "SERIAL8": "BIGSERIAL",
    "BOOL": "BOOLEAN",
    "DECIMAL": "NUMERIC",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
    "TIMESTAMP WITHOUT TIME ZONE": "TIMESTAMP",
    "TIMESTAMP WITH TIME ZONE": "TIMESTAMPTZ",
    "TIME WITHOUT TIME ZONE": "TIME",
    "TIME WITH TIME ZONE": "TIMETZ",
}


def normalize_type(text: str) -> str:
    """Canonical spelling of a column type, e.g. ``int`` -> ``INTEGER``, ``numeric( 10 , 2 )`` -> ``NUMERIC(10,2)``."""
    compact = re.sub(r"\s+", " ", text.strip().upper())
    compact = re.sub(r"\s*\(\s*", "(", compact)
    compact = re.sub(r"\s*\)", ")", compact)
    compact = re.sub(r"\s*,\s*", ",", compact)
    compact = re.sub(r"\s*\[\s*", "[", compact)
    compact = re.sub(r"\s*\]", "]", compact)
    match = re.match(r"^([A-Z][A-Z0-9_ ]*?)(\(.*\))?((?:\[\d*\])*)$", compact)
    if not match:
        if not compact:
            raise DdlParseError("empty column type")
        return compact
    base, params, array = match.group(1).strip(), match.group(2) or "", match.group(3) or ""
    base = _TYPE_ALIASES.get(base, base)
    return f"{base}{params}{array}"


# --------------------------------------------------------------------------
# Tokeniser
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # word | ident | string | number | punct
    value: str

    def is_word(self, *values: str) -> bool:
        return self.kind == "word" and self.value.upper() in values


_TWO_CHAR_PUNCT = ("<=", ">=", "<>", "!=", "::", "||")


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif text.startswith("--", i):
            end = text.find("\n", i)
            i = n if end < 0 else end + 1
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end < 0:
                raise DdlParseError("unterminated block comment")
            i = end + 2
        elif ch == "'":
            j = i + 1
            buf = []
            while True:
                if j >= n:
                    raise DdlParseError("unterminated string literal")
                if text[j] == "'":
                    if j + 1 < n and text[j + 1] == "'":
                        buf.append("''")
                        j += 2
                        continue
                    break
                buf.append(text[j])
                j += 1
            tokens.append(_Token("string", "'" + "".join(buf) + "'"))
            i = j + 1
        elif ch in "\"`[":
            close = {'"': '"', "`": "`", "[": "]"}[ch]
            j = i + 1
            buf = []
            while True:
                if j >= n:
                    raise DdlParseError("unterminated quoted identifier")
                if text[j] == close:
                    if close != "]" and j + 1 < n and text[j + 1] == close:
                        buf.append(close)
                        j += 2
                        continue
                    break
                buf.append(text[j])
                j += 1
            name = "".join(buf)
            if not name:
                raise DdlParseError("empty quoted identifier")
            tokens.append(_Token("ident", name))
            i = j + 1
        elif ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in "_$"):
                j += 1
            tokens.append(_Token("word", text[i:j]))
            i = j
        elif ch.isdigit() or (ch == "." and i + 1 < n and text[i + 1].isdigit()):
            j = i + 1
            while j < n and (text[j].isdigit() or text[j] == "."):
                j += 1
            tokens.append(_Token("number", text[i:j]))
            i = j
        else:
            pair = text[i : i + 2]
            if pair in _TWO_CHAR_PUNCT:
                tokens.append(_Token("punct", pair))
                i += 2
            else:
                tokens.append(_Token("punct", ch))
                i += 1
    return tokens


def _split(tokens: list[_Token], separator: str) -> list[list[_Token]]:
    """Split on a punctuation token at parenthesis depth zero; drops empty groups for ';'."""
    groups: list[list[_Token]] = [[]]
    depth = 0
    for tok in tokens:
        if tok.kind == "punct" and tok.value == "(":
            depth += 1
        elif tok.kind == "punct" and tok.value == ")":
            depth -= 1
            if depth < 0:
                raise DdlParseError("unbalanced parentheses")
        if depth == 0 and tok.kind == "punct" and tok.value == separator:
            groups.append([])
            continue
        groups[-1].append(tok)
    if depth != 0:
        raise DdlParseError("unbalanced parentheses")
    return groups


_EXPR_KEYWORDS = frozenset(
    "NULL TRUE FALSE AND OR NOT IN IS BETWEEN LIKE ILIKE CURRENT_TIMESTAMP CURRENT_DATE CURRENT_TIME CASE WHEN THEN ELSE END".split()
)


def _render_expression(tokens: list[_Token]) -> str:
    out: list[str] = []
    prev: _Token | None = None
    for position, tok in enumerate(tokens):
        if tok.kind == "word":
            text = tok.value.upper() if tok.value.upper() in _EXPR_KEYWORDS else tok.value.lower()
        elif tok.kind == "ident":
            text = quote_identifier(tok.value)
        else:
            text = tok.value
        if prev is not None:
            glue = (
                (prev.kind == "punct" and prev.value in ("(", ".", "::"))
                or (position == 1 and prev.kind == "punct" and prev.value in ("-", "+"))
                or (tok.kind == "punct" and tok.value in (")", ",", ".", "::"))
                or (
                    tok.kind == "punct"
                    and tok.value == "("
                    and (prev.kind == "ident" or (prev.kind == "word" and prev.value.upper() not in _EXPR_KEYWORDS))
                )
            )
            if not glue:
                out.append(" ")
        out.append(text)
        prev = tok
    return "".join(out)


def _render_type(tokens: list[_Token]) -> str:
    return normalize_type(" ".join(tok.value for tok in tokens))


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------

_COLUMN_STOP = frozenset(
    "CONSTRAINT NOT NULL DEFAULT PRIMARY UNIQUE REFERENCES CHECK COLLATE GENERATED AUTOINCREMENT AUTO_INCREMENT IDENTITY".split()
)
_TABLE_CONSTRAINT_START = frozenset("CONSTRAINT PRIMARY UNIQUE FOREIGN CHECK".split())
_FK_ACTIONS = ("CASCADE", "RESTRICT", "NO ACTION", "SET NULL", "SET DEFAULT")


class _Cursor:
    def __init__(self, tokens: list[_Token], statement: int) -> None:
        self.tokens = tokens
        self.pos = 0
        self.statement = statement

    def error(self, message: str) -> DdlParseError:
        return DdlParseError(f"statement {self.statement}: {message}", statement=self.statement)

    def peek(self, offset: int = 0) -> _Token | None:
        index = self.pos + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def at_end(self) -> bool:
        return self.pos >= len(self.tokens)

    def next(self) -> _Token:
        tok = self.peek()
        if tok is None:
            raise self.error("unexpected end of statement")
        self.pos += 1
        return tok

    def accept_word(self, *values: str) -> bool:
        tok = self.peek()
        if tok is not None and tok.is_word(*values):
            self.pos += 1
            return True
        return False

    def expect_word(self, value: str) -> None:
        if not self.accept_word(value):
            tok = self.peek()
            raise self.error(f"expected {value}, found {tok.value if tok else 'end of statement'!r}")

    def accept_punct(self, value: str) -> bool:
        tok = self.peek()
        if tok is not None and tok.kind == "punct" and tok.value == value:
            self.pos += 1
            return True
        return False

    def expect_punct(self, value: str) -> None:
        if not self.accept_punct(value):
            tok = self.peek()
            raise self.error(f"expected {value!r}, found {tok.value if tok else 'end of statement'!r}")

    def identifier(self) -> str:
        tok = self.next()
        if tok.kind == "ident":
            return tok.value
        if tok.kind == "word":
            return tok.value.lower()
        raise self.error(f"expected identifier, found {tok.value!r}")

    def qualified_name(self) -> str:
        name = self.identifier()
        while self.accept_punct("."):
            name = name + "." + self.identifier()
        return name

    def parenthesized(self) -> list[_Token]:
        """Consume ``( ... )`` and return the inner tokens."""
        self.expect_punct("(")
        depth = 1
        start = self.pos
        while True:
            tok = self.next()
            if tok.kind == "punct" and tok.value == "(":
                depth += 1
            elif tok.kind == "punct" and tok.value == ")":
                depth -= 1
                if depth == 0:
                    return self.tokens[start : self.pos - 1]

    def identifier_list(self) -> tuple[str, ...]:
        inner = _Cursor(self.parenthesized(), self.statement)
        names = []
        while True:
            names.append(inner.identifier())
            if inner.at_end():
                break
            inner.expect_punct(",")
        return tuple(names)


@dataclass
class _RawConstraint:
    name: str | None
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None
    inline_column: str | None = None


def _parse_fk_tail(cur: _Cursor, raw: _RawConstraint) -> None:
    raw.ref_table = cur.qualified_name()
    tok = cur.peek()
    if tok is not None and tok.kind == "punct" and tok.value == "(":
        raw.ref_columns = cur.identifier_list()
    while cur.accept_word("ON"):
        if cur.accept_word("DELETE"):
            target = "on_delete"
        elif cur.accept_word("UPDATE"):
            target = "on_update"
        else:
            raise cur.error("expected DELETE or UPDATE after ON")
        if cur.accept_word("CASCADE"):
            action = "CASCADE"
        elif cur.accept_word("RESTRICT"):
            action = "RESTRICT"
        elif cur.accept_word("NO"):
            cur.expect_word("ACTION")
            action = "NO ACTION"
        elif cur.accept_word("SET"):
            if cur.accept_word("NULL"):
                action = "SET NULL"
            elif cur.accept_word("DEFAULT"):
                action = "SET DEFAULT"
            else:
                raise cur.error("expected NULL or DEFAULT after SET")
        else:
            raise cur.error("unsupported referential action")
        setattr(raw, target, action)


def _parse_column(cur: _Cursor, raws: list[_RawConstraint]) -> Column:
    name = cur.identifier()
    type_tokens: list[_Token] = []
    depth = 0
    while not cur.at_end():
        tok = cur.peek()
        assert tok is not None
        if depth == 0 and tok.kind == "word" and tok.value.upper() in _COLUMN_STOP:
            break
        if tok.kind == "punct" and tok.value == "(":
            depth += 1
        elif tok.kind == "punct" and tok.value == ")":
            depth -= 1
        type_tokens.append(cur.next())
    if not type_tokens:
        raise cur.error(f"column {name!r} has no type")
    for tok in type_tokens:
        if tok.kind not in ("word", "number", "punct", "ident") or (
            tok.kind == "punct" and tok.value not in ("(", ")", ",", "[", "]")
        ):
            raise cur.error(f"unsupported token {tok.value!r} in type of column {name!r}")
    col_type = _render_type(type_tokens)
    nullable = True
    explicit_null: bool | None = None
    default: str | None = None
    while not cur.at_end():
        constraint_name = None
        if cur.accept_word("CONSTRAINT"):
            constraint_name = cur.identifier()
        if cur.accept_word("NOT"):
            cur.expect_word("NULL")
            if explicit_null is True:
                raise cur.error(f"column {name!r} is declared both NULL and NOT NULL")
            explicit_null = False
            nullable = False
        elif cur.accept_word("NULL"):
            if explicit_null is False:
                raise cur.error(f"column {name!r} is declared both NULL and NOT NULL")
            explicit_null = True
        elif cur.accept_word("DEFAULT"):
            if default is not None:
                raise cur.error(f"column {name!r} has more than one DEFAULT")
            expr: list[_Token] = [cur.next()]
            if expr[0].kind == "punct" and expr[0].value == "(":
                cur.pos -= 1
                expr = [_Token("punct", "(")] + cur.parenthesized() + [_Token("punct", ")")]
            elif expr[0].kind == "punct" and expr[0].value in ("-", "+"):
                expr.append(cur.next())
            nested = 0
            while not cur.at_end():
                tok = cur.peek()
                assert tok is not None
                if nested == 0 and tok.kind == "word" and tok.value.upper() in _COLUMN_STOP:
                    break
                if tok.kind == "punct" and tok.value == "(":
                    nested += 1
                elif tok.kind == "punct" and tok.value == ")":
                    nested -= 1
                expr.append(cur.next())
            default = _render_expression(expr)
        elif cur.accept_word("PRIMARY"):
            cur.expect_word("KEY")
            cur.accept_word("ASC")
            raws.append(_RawConstraint(constraint_name, PRIMARY_KEY, (name,), inline_column=name))
            nullable = False
        elif cur.accept_word("UNIQUE"):
            raws.append(_RawConstraint(constraint_name, UNIQUE, (name,), inline_column=name))
        elif cur.accept_word("REFERENCES"):
            raw = _RawConstraint(constraint_name, FOREIGN_KEY, (name,), inline_column=name)
            _parse_fk_tail(cur, raw)
            raws.append(raw)
        elif cur.accept_word("CHECK"):
            expression = _render_expression(cur.parenthesized())
            raws.append(_RawConstraint(constraint_name, CHECK, (name,), expression=expression, inline_column=name))
        else:
            tok = cur.peek()
            raise cur.error(f"unsupported column option {tok.value if tok else ''!r} on column {name!r}")
    return Column(name=name, type=col_type, nullable=nullable, default=default)


def _parse_table_constraint(cur: _Cursor) -> _RawConstraint:
    name = None
    if cur.accept_word("CONSTRAINT"):
        name = cur.identifier()
    if cur.accept_word("PRIMARY"):
        cur.expect_word("KEY")
        raw = _RawConstraint(name, PRIMARY_KEY, cur.identifier_list())
    elif cur.accept_word("UNIQUE"):
        raw = _RawConstraint(name, UNIQUE, cur.identifier_list())
    elif cur.accept_word("FOREIGN"):
        cur.expect_word("KEY")
        raw = _RawConstraint(name, FOREIGN_KEY, cur.identifier_list())
        cur.expect_word("REFERENCES")
        _parse_fk_tail(cur, raw)
    elif cur.accept_word("CHECK"):
        raw = _RawConstraint(name, CHECK, (), expression=_render_expression(cur.parenthesized()))
    else:
        tok = cur.peek()
        raise cur.error(f"unsupported table constraint {tok.value if tok else ''!r}")
    if not cur.at_end():
        raise cur.error(f"unexpected {cur.peek().value!r} after table constraint")  # type: ignore[union-attr]
    return raw


def _default_constraint_name(table: str, raw: _RawConstraint, check_counter: list[int]) -> str:
    base = table.replace(".", "_")
    cols = "_".join(raw.columns)
    if raw.kind == PRIMARY_KEY:
        return f"{base}_pkey"
    if raw.kind == UNIQUE:
        return f"{base}_{cols}_key"
    if raw.kind == FOREIGN_KEY:
        return f"{base}_{cols}_fkey"
    if raw.inline_column is not None:
        return f"{base}_{raw.inline_column}_check"
    check_counter[0] += 1
    return f"{base}_check{check_counter[0]}"


def _parse_create_table(cur: _Cursor) -> Table:
    if cur.accept_word("IF"):
        cur.expect_word("NOT")
        cur.expect_word("EXISTS")
    name = cur.qualified_name()
    body = cur.parenthesized()
    if not cur.at_end():
        raise cur.error(f"unsupported table option {cur.peek().value!r} after CREATE TABLE {name}")  # type: ignore[union-attr]
    columns: list[Column] = []
    raws: list[_RawConstraint] = []
    for element in _split(body, ","):
        if not element:
            raise cur.error(f"empty element in CREATE TABLE {name}")
        sub = _Cursor(element, cur.statement)
        first = element[0]
        if first.kind == "word" and first.value.upper() in _TABLE_CONSTRAINT_START:
            raws.append(_parse_table_constraint(sub))
        else:
            columns.append(_parse_column(sub, raws))
    counter = [0]
    constraints = []
    for raw in raws:
        constraints.append(
            Constraint(
                name=raw.name or _default_constraint_name(name, raw, counter),
                kind=raw.kind,
                columns=raw.columns,
                ref_table=raw.ref_table,
                ref_columns=raw.ref_columns,
                on_delete=raw.on_delete,
                on_update=raw.on_update,
                expression=raw.expression,
            )
        )
    return Table(name=name, columns=tuple(columns), constraints=tuple(constraints))


def _parse_create_index(cur: _Cursor, unique: bool) -> Index:
    if cur.accept_word("CONCURRENTLY"):
        pass
    if cur.accept_word("IF"):
        cur.expect_word("NOT")
        cur.expect_word("EXISTS")
    tok = cur.peek()
    if tok is not None and tok.is_word("ON"):
        raise cur.error("CREATE INDEX requires an index name")
    name = cur.qualified_name()
    cur.expect_word("ON")
    table = cur.qualified_name()
    if cur.accept_word("USING"):
        method = cur.identifier()
        if method != "btree":
            raise cur.error(f"unsupported index method {method!r}")
    inner = _split(cur.parenthesized(), ",")
    columns: list[str] = []
    descending: list[bool] = []
    for part in inner:
        sub = _Cursor(part, cur.statement)
        if not part or part[0].kind not in ("word", "ident"):
            raise cur.error(f"index {name!r}: only plain column references are supported")
        columns.append(sub.identifier())
        desc = False
        if sub.accept_word("DESC"):
            desc = True
        else:
            sub.accept_word("ASC")
        if not sub.at_end():
            raise cur.error(f"index {name!r}: only plain column references are supported")
        descending.append(desc)
    where = None
    if cur.accept_word("WHERE"):
        where = _render_expression(cur.tokens[cur.pos :])
        cur.pos = len(cur.tokens)
        if not where:
            raise cur.error(f"index {name!r}: empty WHERE clause")
    if not cur.at_end():
        raise cur.error(f"unexpected {cur.peek().value!r} after CREATE INDEX {name}")  # type: ignore[union-attr]
    return Index(name=name, table=table, columns=tuple(columns), unique=unique, descending=tuple(descending), where=where)


def parse_schema(ddl: str) -> Schema:
    """Parse a DDL script into a validated, normalized :class:`Schema`."""
    if not isinstance(ddl, str):
        raise TypeError("ddl must be a string")
    tables: list[Table] = []
    indexes: list[Index] = []
    statements = [s for s in _split(_tokenize(ddl), ";") if s]
    for number, statement in enumerate(statements, start=1):
        cur = _Cursor(statement, number)
        if not cur.accept_word("CREATE"):
            raise cur.error(f"unsupported statement starting with {statement[0].value!r}")
        if cur.accept_word("TABLE"):
            tables.append(_parse_create_table(cur))
        elif cur.accept_word("UNIQUE"):
            cur.expect_word("INDEX")
            indexes.append(_parse_create_index(cur, unique=True))
        elif cur.accept_word("INDEX"):
            indexes.append(_parse_create_index(cur, unique=False))
        else:
            tok = cur.peek()
            raise cur.error(f"unsupported CREATE {tok.value if tok else ''}")
    return build_schema(tables, indexes)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def _is_key(table: Table, indexes: Iterable[Index], columns: tuple[str, ...]) -> bool:
    wanted = set(columns)
    for constraint in table.constraints:
        if constraint.kind in (PRIMARY_KEY, UNIQUE) and set(constraint.columns) == wanted and len(constraint.columns) == len(columns):
            return True
    for index in indexes:
        if index.table == table.name and index.unique and index.where is None and set(index.columns) == wanted and len(index.columns) == len(columns):
            return True
    return False


def build_schema(tables: Iterable[Table], indexes: Iterable[Index] = ()) -> Schema:
    """Validate tables/indexes, normalize them and return a :class:`Schema`.

    Raises :class:`SchemaValidationError` (fail closed) on any structural problem.
    Tables and indexes are sorted by name so equal inputs yield equal schemas.
    """
    tables = list(tables)
    indexes = list(indexes)
    by_name: dict[str, Table] = {}
    for table in tables:
        if table.name in by_name:
            raise SchemaValidationError("duplicate_table", f"table {table.name!r} is defined more than once", table=table.name)
        if not table.columns:
            raise SchemaValidationError("empty_table", f"table {table.name!r} has no columns", table=table.name)
        seen: set[str] = set()
        for column in table.columns:
            if column.name in seen:
                raise SchemaValidationError(
                    "duplicate_column",
                    f"column {column.name!r} is defined more than once in table {table.name!r}",
                    table=table.name,
                    column=column.name,
                )
            seen.add(column.name)
        by_name[table.name] = table

    constraint_names: set[str] = set()
    normalized: dict[str, Table] = {}
    for table in tables:
        primary_keys = [c for c in table.constraints if c.kind == PRIMARY_KEY]
        if len(primary_keys) > 1:
            raise SchemaValidationError("multiple_primary_keys", f"table {table.name!r} declares more than one primary key", table=table.name)
        pk_columns = set(primary_keys[0].columns) if primary_keys else set()
        for constraint in table.constraints:
            if constraint.kind not in CONSTRAINT_KINDS:
                raise ValueError(f"unknown constraint kind: {constraint.kind!r}")
            if constraint.name in constraint_names:
                raise SchemaValidationError(
                    "duplicate_constraint", f"constraint name {constraint.name!r} is used more than once", table=table.name, name=constraint.name
                )
            constraint_names.add(constraint.name)
            if constraint.kind != CHECK and not constraint.columns:
                raise SchemaValidationError("unknown_column", f"constraint {constraint.name!r} names no columns", table=table.name, name=constraint.name)
            if len(set(constraint.columns)) != len(constraint.columns):
                raise SchemaValidationError(
                    "duplicate_column", f"constraint {constraint.name!r} repeats a column", table=table.name, name=constraint.name
                )
            for column in constraint.columns:
                if table.column(column) is None:
                    raise SchemaValidationError(
                        "unknown_column",
                        f"constraint {constraint.name!r} references unknown column {column!r} of table {table.name!r}",
                        table=table.name,
                        column=column,
                        name=constraint.name,
                    )
        columns = tuple(replace(c, nullable=False) if c.name in pk_columns else c for c in table.columns)
        normalized[table.name] = replace(table, columns=columns)

    index_names: set[str] = set()
    for index in indexes:
        if index.name in index_names or index.name in constraint_names:
            raise SchemaValidationError("duplicate_index", f"index name {index.name!r} is used more than once", table=index.table, name=index.name)
        index_names.add(index.name)
        table = normalized.get(index.table)
        if table is None:
            raise SchemaValidationError("unknown_table", f"index {index.name!r} is on unknown table {index.table!r}", table=index.table, name=index.name)
        if not index.columns:
            raise SchemaValidationError("unknown_column", f"index {index.name!r} names no columns", table=index.table, name=index.name)
        if len(set(index.columns)) != len(index.columns):
            raise SchemaValidationError("duplicate_column", f"index {index.name!r} repeats a column", table=index.table, name=index.name)
        for column in index.columns:
            if table.column(column) is None:
                raise SchemaValidationError(
                    "unknown_column",
                    f"index {index.name!r} references unknown column {column!r} of table {index.table!r}",
                    table=index.table,
                    column=column,
                    name=index.name,
                )

    # Foreign keys: resolve implicit targets, then check target table/columns/key.
    for name, table in list(normalized.items()):
        new_constraints = []
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                constraint = _resolve_foreign_key(table, constraint, normalized, indexes)
            new_constraints.append(constraint)
        normalized[name] = replace(table, constraints=tuple(new_constraints))

    ordered_tables = tuple(normalized[name] for name in sorted(normalized))
    ordered_indexes = tuple(sorted(indexes, key=lambda index: index.name))
    return Schema(tables=ordered_tables, indexes=ordered_indexes)


def _resolve_foreign_key(table: Table, fk: Constraint, tables: dict[str, Table], indexes: list[Index]) -> Constraint:
    target = tables.get(fk.ref_table or "")
    if target is None:
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"foreign key {fk.name!r} on {table.name!r} references unknown table {fk.ref_table!r}",
            table=table.name,
            name=fk.name,
        )
    ref_columns = fk.ref_columns
    if not ref_columns:
        pk = target.primary_key
        if pk is None:
            raise SchemaValidationError(
                "invalid_foreign_key",
                f"foreign key {fk.name!r} on {table.name!r} names no columns and {target.name!r} has no primary key",
                table=table.name,
                name=fk.name,
            )
        ref_columns = pk.columns
    for column in ref_columns:
        if target.column(column) is None:
            raise SchemaValidationError(
                "invalid_foreign_key",
                f"foreign key {fk.name!r} on {table.name!r} references unknown column {column!r} of {target.name!r}",
                table=table.name,
                column=column,
                name=fk.name,
            )
    if len(ref_columns) != len(fk.columns):
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"foreign key {fk.name!r} on {table.name!r} has {len(fk.columns)} column(s) but references {len(ref_columns)}",
            table=table.name,
            name=fk.name,
        )
    if not _is_key(target, indexes, ref_columns):
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"foreign key {fk.name!r} on {table.name!r} references {target.name}({', '.join(ref_columns)}) which is not a primary key or unique key",
            table=table.name,
            name=fk.name,
        )
    return replace(fk, ref_columns=ref_columns)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def _qualified(name: str) -> str:
    return ".".join(quote_identifier(part) for part in name.split("."))


def _column_list(columns: Iterable[str]) -> str:
    return ", ".join(quote_identifier(column) for column in columns)


def render_column(column: Column) -> str:
    parts = [quote_identifier(column.name), column.type]
    if not column.nullable:
        parts.append("NOT NULL")
    if column.default is not None:
        parts.append(f"DEFAULT {column.default}")
    return " ".join(parts)


def render_constraint(constraint: Constraint) -> str:
    head = f"CONSTRAINT {quote_identifier(constraint.name)} "
    if constraint.kind == PRIMARY_KEY:
        return head + f"PRIMARY KEY ({_column_list(constraint.columns)})"
    if constraint.kind == UNIQUE:
        return head + f"UNIQUE ({_column_list(constraint.columns)})"
    if constraint.kind == CHECK:
        return head + f"CHECK ({constraint.expression})"
    text = head + (
        f"FOREIGN KEY ({_column_list(constraint.columns)}) REFERENCES {_qualified(constraint.ref_table or '')} "
        f"({_column_list(constraint.ref_columns)})"
    )
    if constraint.on_delete:
        text += f" ON DELETE {constraint.on_delete}"
    if constraint.on_update:
        text += f" ON UPDATE {constraint.on_update}"
    return text


def render_create_table(table: Table, *, include_foreign_keys: bool = True) -> str:
    elements = [render_column(column) for column in table.columns]
    for constraint in table.constraints:
        if constraint.kind == FOREIGN_KEY and not include_foreign_keys:
            continue
        elements.append(render_constraint(constraint))
    body = ",\n  ".join(elements)
    return f"CREATE TABLE {_qualified(table.name)} (\n  {body}\n);"


def render_create_index(index: Index) -> str:
    cols = ", ".join(
        quote_identifier(column) + (" DESC" if desc else "") for column, desc in zip(index.columns, index.descending)
    )
    unique = "UNIQUE " if index.unique else ""
    text = f"CREATE {unique}INDEX {_qualified(index.name)} ON {_qualified(index.table)} ({cols})"
    if index.where:
        text += f" WHERE {index.where}"
    return text + ";"
