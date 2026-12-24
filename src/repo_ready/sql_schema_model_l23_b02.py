"""Structured DDL parser and normalized SQL schema model.

:func:`parse_schema` turns a string of ``CREATE TABLE`` and
``CREATE [UNIQUE] INDEX`` statements into an immutable :class:`Schema`:

- identifiers are case-folded to lower case unless double-quoted;
- column types are upper-cased with common aliases collapsed
  (``int`` -> ``INTEGER``, ``character varying(20)`` -> ``VARCHAR(20)``);
- inline ``PRIMARY KEY`` / ``UNIQUE`` / ``REFERENCES`` clauses become
  table-level :class:`Constraint` objects with deterministic default names
  (``<table>_pkey``, ``<table>_<cols>_key``, ``<table>_<cols>_fkey``);
- primary-key columns are always ``NOT NULL``;
- tables, constraints and indexes are sorted by name (columns keep their
  declaration order).

Anything outside that subset (``CHECK``, ``ALTER``, qualified names, ...)
raises :class:`DDLParseError` rather than being silently skipped.  Every
parsed schema is checked by :func:`validate_schema`, which raises
:class:`SchemaValidationError` (with a machine-readable ``code``) for
duplicate names, unknown columns and invalid foreign-key targets.  Only the
Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import NamedTuple

__all__ = [
    "FOREIGN_KEY",
    "PRIMARY_KEY",
    "UNIQUE",
    "Column",
    "Constraint",
    "DDLParseError",
    "Index",
    "Schema",
    "SchemaError",
    "SchemaValidationError",
    "Table",
    "parse_schema",
    "validate_schema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"


class SchemaError(ValueError):
    """Base class for schema parsing and validation failures."""


class DDLParseError(SchemaError):
    """The DDL text is malformed or uses an unsupported construct."""


class SchemaValidationError(SchemaError):
    """The schema is structurally invalid; ``code`` names the rule broken."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class Constraint:
    name: str
    kind: str
    columns: tuple[str, ...]
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        return next((col for col in self.columns if col.name == name), None)

    @property
    def primary_key(self) -> Constraint | None:
        return next((c for c in self.constraints if c.kind == PRIMARY_KEY), None)


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)


# --------------------------------------------------------------------------
# Tokenizer
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    | (?P<quoted>"(?:[^"]|"")*")
    | (?P<string>'(?:[^']|'')*')
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<number>\d+(?:\.\d+)?)
    | (?P<punct>[(),;])
    | (?P<op>[^\s\w'"(),;]+)
    """,
    re.VERBOSE | re.DOTALL,
)


class _Token(NamedTuple):
    kind: str
    text: str
    pos: int


def _tokenize(ddl: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(ddl):
        match = _TOKEN_RE.match(ddl, pos)
        if match is None:
            raise DDLParseError(f"unterminated literal or invalid character at offset {pos}")
        kind = match.lastgroup or ""
        if kind != "space":
            tokens.append(_Token(kind, match.group(), pos))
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


class _Stream:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def done(self) -> bool:
        return self._pos >= len(self._tokens)

    def peek(self) -> _Token | None:
        return None if self.done() else self._tokens[self._pos]

    def next(self) -> _Token:
        token = self.peek()
        if token is None:
            raise DDLParseError("unexpected end of statement")
        self._pos += 1
        return token

    def at_keyword(self, *words: str) -> bool:
        token = self.peek()
        return token is not None and token.kind == "word" and token.text.upper() in words

    def at_punct(self, text: str) -> bool:
        token = self.peek()
        return token is not None and token.kind == "punct" and token.text == text

    def accept_keyword(self, *words: str) -> str | None:
        if not self.at_keyword(*words):
            return None
        return self.next().text.upper()

    def expect_keyword(self, *words: str) -> str:
        found = self.accept_keyword(*words)
        if found is None:
            raise DDLParseError(f"expected {' or '.join(words)}, found {self._describe()}")
        return found

    def expect_punct(self, text: str) -> None:
        if not self.at_punct(text):
            raise DDLParseError(f"expected {text!r}, found {self._describe()}")
        self.next()

    def expect_end(self) -> None:
        if not self.done():
            raise DDLParseError(f"unexpected {self._describe()}")

    def identifier(self) -> str:
        token = self.next()
        if token.kind == "word":
            return token.text.lower()
        if token.kind == "quoted":
            return token.text[1:-1].replace('""', '"')
        raise DDLParseError(f"expected identifier, found {token.text!r} at offset {token.pos}")

    def _describe(self) -> str:
        token = self.peek()
        return "end of statement" if token is None else f"{token.text!r} at offset {token.pos}"


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
    "DECIMAL": "NUMERIC",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
}
_COLUMN_KEYWORDS = (
    "CONSTRAINT",
    "NOT",
    "NULL",
    "DEFAULT",
    "PRIMARY",
    "UNIQUE",
    "REFERENCES",
    "CHECK",
    "COLLATE",
    "GENERATED",
)
_TABLE_CONSTRAINT_KEYWORDS = ("CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK", "EXCLUDE")


def parse_schema(ddl: str) -> Schema:
    """Parse *ddl* into a validated, normalized :class:`Schema`."""
    tables: list[Table] = []
    indexes: list[Index] = []
    for statement in _split_statements(_tokenize(ddl)):
        stream = _Stream(statement)
        stream.expect_keyword("CREATE")
        unique = stream.accept_keyword("UNIQUE") is not None
        if not unique and stream.accept_keyword("TABLE"):
            tables.append(_parse_table(stream))
        elif stream.accept_keyword("INDEX"):
            indexes.append(_parse_index(stream, unique))
        else:
            raise DDLParseError("only CREATE TABLE and CREATE [UNIQUE] INDEX statements are supported")
    schema = Schema(
        tables=tuple(sorted(_resolve_foreign_keys(tables), key=lambda t: t.name)),
        indexes=tuple(sorted(indexes, key=lambda i: i.name)),
    )
    validate_schema(schema)
    return schema


def _accept_if_not_exists(stream: _Stream) -> None:
    if stream.accept_keyword("IF"):
        stream.expect_keyword("NOT")
        stream.expect_keyword("EXISTS")


def _parse_table(stream: _Stream) -> Table:
    _accept_if_not_exists(stream)
    name = stream.identifier()
    columns: list[Column] = []
    constraints: list[Constraint] = []
    for element in _split_elements(stream):
        element_stream = _Stream(element)
        if element_stream.at_keyword(*_TABLE_CONSTRAINT_KEYWORDS):
            constraints.append(_parse_table_constraint(element_stream, name))
        else:
            columns.append(_parse_column(element_stream, name, constraints))
        element_stream.expect_end()
    stream.expect_end()
    pk_columns = {col for c in constraints if c.kind == PRIMARY_KEY for col in c.columns}
    columns = [replace(col, nullable=False) if col.name in pk_columns else col for col in columns]
    return Table(name, tuple(columns), tuple(sorted(constraints, key=lambda c: c.name)))


def _split_elements(stream: _Stream) -> list[list[_Token]]:
    """Consume ``( ... )`` and split its body on top-level commas."""
    stream.expect_punct("(")
    elements: list[list[_Token]] = [[]]
    depth = 0
    while True:
        token = stream.next()
        if token.kind == "punct" and token.text == ")" and depth == 0:
            break
        if token.kind == "punct" and token.text == "," and depth == 0:
            elements.append([])
            continue
        if token.kind == "punct" and token.text == "(":
            depth += 1
        elif token.kind == "punct" and token.text == ")":
            depth -= 1
        elements[-1].append(token)
    if any(not element for element in elements) and elements != [[]]:
        raise DDLParseError("empty element in table definition")
    return [element for element in elements if element]


def _parse_identifier_list(stream: _Stream) -> tuple[str, ...]:
    stream.expect_punct("(")
    names = [stream.identifier()]
    while stream.at_punct(","):
        stream.next()
        names.append(stream.identifier())
    stream.expect_punct(")")
    return tuple(names)


def _parse_column(stream: _Stream, table: str, constraints: list[Constraint]) -> Column:
    name = stream.identifier()
    data_type = _parse_type(stream)
    nullable = True
    default: str | None = None
    while not stream.done():
        constraint_name = stream.identifier() if stream.accept_keyword("CONSTRAINT") else None
        if stream.accept_keyword("NOT"):
            stream.expect_keyword("NULL")
            nullable = False
        elif stream.accept_keyword("NULL"):
            nullable = True
        elif stream.accept_keyword("DEFAULT"):
            default = _parse_default(stream)
        elif stream.accept_keyword("PRIMARY"):
            stream.expect_keyword("KEY")
            nullable = False
            constraints.append(Constraint(constraint_name or f"{table}_pkey", PRIMARY_KEY, (name,)))
        elif stream.accept_keyword("UNIQUE"):
            constraints.append(Constraint(constraint_name or f"{table}_{name}_key", UNIQUE, (name,)))
        elif stream.accept_keyword("REFERENCES"):
            fk_name = constraint_name or f"{table}_{name}_fkey"
            constraints.append(_parse_references(stream, fk_name, (name,)))
        else:
            raise DDLParseError(f"unsupported clause in column {table}.{name}: {stream.next().text!r}")
    return Column(name, data_type, nullable, default)


def _parse_type(stream: _Stream) -> str:
    words: list[str] = []
    while not stream.done() and not stream.at_keyword(*_COLUMN_KEYWORDS) and not stream.at_punct("("):
        token = stream.next()
        if token.kind != "word":
            raise DDLParseError(f"invalid column type token {token.text!r} at offset {token.pos}")
        words.append(token.text.upper())
    if not words:
        raise DDLParseError("column is missing a data type")
    base = " ".join(words)
    data_type = _TYPE_ALIASES.get(base, base)
    if stream.at_punct("("):
        stream.next()
        args = [stream.next().text]
        while stream.at_punct(","):
            stream.next()
            args.append(stream.next().text)
        stream.expect_punct(")")
        data_type += "(" + ",".join(args) + ")"
    return data_type


def _parse_default(stream: _Stream) -> str:
    parts: list[str] = []
    depth = 0
    while not stream.done() and (depth > 0 or not parts or not stream.at_keyword(*_COLUMN_KEYWORDS)):
        token = stream.next()
        if token.kind == "punct":
            depth += {"(": 1, ")": -1}.get(token.text, 0)
        parts.append(token.text.upper() if token.kind == "word" else token.text)
    if depth != 0:
        raise DDLParseError("unbalanced parentheses in DEFAULT expression")
    text = ""
    for part in parts:
        if text and not text.endswith("(") and part not in (")", ",", "("):
            text += " "
        text += part
    return text


def _parse_table_constraint(stream: _Stream, table: str) -> Constraint:
    name = stream.identifier() if stream.accept_keyword("CONSTRAINT") else None
    kind = stream.expect_keyword("PRIMARY", "UNIQUE", "FOREIGN", "CHECK", "EXCLUDE")
    if kind in ("CHECK", "EXCLUDE"):
        raise DDLParseError(f"{kind} constraints are not supported (table {table})")
    if kind == "PRIMARY":
        stream.expect_keyword("KEY")
        return Constraint(name or f"{table}_pkey", PRIMARY_KEY, _parse_identifier_list(stream))
    if kind == "UNIQUE":
        columns = _parse_identifier_list(stream)
        return Constraint(name or f"{table}_{'_'.join(columns)}_key", UNIQUE, columns)
    stream.expect_keyword("KEY")
    columns = _parse_identifier_list(stream)
    stream.expect_keyword("REFERENCES")
    return _parse_references(stream, name or f"{table}_{'_'.join(columns)}_fkey", columns)


def _parse_references(stream: _Stream, name: str, columns: tuple[str, ...]) -> Constraint:
    ref_table = stream.identifier()
    ref_columns = _parse_identifier_list(stream) if stream.at_punct("(") else ()
    actions: dict[str, str] = {}
    while stream.accept_keyword("ON"):
        event = stream.expect_keyword("DELETE", "UPDATE")
        action = stream.expect_keyword("CASCADE", "RESTRICT", "SET", "NO")
        if action == "SET":
            action += " " + stream.expect_keyword("NULL", "DEFAULT")
        elif action == "NO":
            action += " " + stream.expect_keyword("ACTION")
        actions[event] = action
    return Constraint(
        name,
        FOREIGN_KEY,
        columns,
        ref_table=ref_table,
        ref_columns=ref_columns,
        on_delete=actions.get("DELETE"),
        on_update=actions.get("UPDATE"),
    )


def _parse_index(stream: _Stream, unique: bool) -> Index:
    _accept_if_not_exists(stream)
    name = stream.identifier()
    stream.expect_keyword("ON")
    table = stream.identifier()
    columns = _parse_identifier_list(stream)
    stream.expect_end()
    return Index(name, table, columns, unique)


def _resolve_foreign_keys(tables: list[Table]) -> list[Table]:
    """Point ``REFERENCES t`` (no column list) at the primary key of ``t``."""
    primary_keys = {t.name: t.primary_key.columns for t in tables if t.primary_key is not None}
    resolved: list[Table] = []
    for table in tables:
        constraints = tuple(
            replace(c, ref_columns=primary_keys[c.ref_table])
            if c.kind == FOREIGN_KEY and not c.ref_columns and c.ref_table in primary_keys
            else c
            for c in table.constraints
        )
        resolved.append(replace(table, constraints=constraints))
    return resolved


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def _first_duplicate(names: list[str]) -> str | None:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            return name
        seen.add(name)
    return None


def validate_schema(schema: Schema) -> None:
    """Raise :class:`SchemaValidationError` unless *schema* is consistent."""
    duplicate = _first_duplicate([table.name for table in schema.tables])
    if duplicate is not None:
        raise SchemaValidationError("duplicate_table", f"table {duplicate!r} is defined more than once")
    tables = {table.name: table for table in schema.tables}
    unique_keys: dict[str, set[tuple[str, ...]]] = {}
    for table in schema.tables:
        for constraint in table.constraints:
            if constraint.kind in (PRIMARY_KEY, UNIQUE):
                unique_keys.setdefault(table.name, set()).add(constraint.columns)
    for index in schema.indexes:
        if index.unique:
            unique_keys.setdefault(index.table, set()).add(index.columns)
    for table in schema.tables:
        _validate_table(table, tables, unique_keys)
    duplicate = _first_duplicate([index.name for index in schema.indexes])
    if duplicate is not None:
        raise SchemaValidationError("duplicate_index", f"index {duplicate!r} is defined more than once")
    for index in schema.indexes:
        target = tables.get(index.table)
        if target is None:
            raise SchemaValidationError("unknown_table", f"index {index.name!r} is on unknown table {index.table!r}")
        _require_columns(target, index.columns, f"index {index.name!r}")


def _validate_table(
    table: Table, tables: dict[str, Table], unique_keys: dict[str, set[tuple[str, ...]]]
) -> None:
    duplicate = _first_duplicate([col.name for col in table.columns])
    if duplicate is not None:
        raise SchemaValidationError(
            "duplicate_column", f"column {duplicate!r} is defined more than once in table {table.name!r}"
        )
    duplicate = _first_duplicate([c.name for c in table.constraints])
    if duplicate is not None:
        raise SchemaValidationError(
            "duplicate_constraint", f"constraint {duplicate!r} is defined more than once in table {table.name!r}"
        )
    if sum(c.kind == PRIMARY_KEY for c in table.constraints) > 1:
        raise SchemaValidationError("multiple_primary_keys", f"table {table.name!r} has more than one primary key")
    for constraint in table.constraints:
        _require_columns(table, constraint.columns, f"constraint {constraint.name!r}")
        if constraint.kind == FOREIGN_KEY:
            _validate_foreign_key(table, constraint, tables, unique_keys)


def _require_columns(table: Table, columns: tuple[str, ...], owner: str) -> None:
    for column in columns:
        if table.column(column) is None:
            raise SchemaValidationError(
                "unknown_column", f"{owner} uses unknown column {column!r} of table {table.name!r}"
            )


def _validate_foreign_key(
    table: Table, fk: Constraint, tables: dict[str, Table], unique_keys: dict[str, set[tuple[str, ...]]]
) -> None:
    where = f"foreign key {fk.name!r} on table {table.name!r}"
    target = tables.get(fk.ref_table or "")
    if target is None:
        raise SchemaValidationError("invalid_foreign_key", f"{where} references unknown table {fk.ref_table!r}")
    if not fk.ref_columns:
        raise SchemaValidationError("invalid_foreign_key", f"{where} has no target columns")
    if len(fk.ref_columns) != len(fk.columns):
        raise SchemaValidationError("invalid_foreign_key", f"{where} column count does not match its target")
    for column in fk.ref_columns:
        if target.column(column) is None:
            raise SchemaValidationError(
                "invalid_foreign_key", f"{where} references unknown column {target.name}.{column}"
            )
    if fk.ref_columns not in unique_keys.get(target.name, set()):
        raise SchemaValidationError(
            "invalid_foreign_key", f"{where} target columns are not a primary key or unique key"
        )
