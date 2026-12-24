"""Parse a subset of SQL DDL into a normalized, validated schema model.

:func:`parse_schema` accepts a script of ``;``-separated statements:

- ``CREATE TABLE [IF NOT EXISTS] name (...)`` with column definitions
  (``NOT NULL``, ``NULL``, ``DEFAULT``, ``PRIMARY KEY``, ``UNIQUE``,
  ``REFERENCES t (cols) [ON DELETE|UPDATE action]``, ``CHECK (...)``, each
  optionally prefixed by ``CONSTRAINT name``) and table constraints
  (``PRIMARY KEY``, ``UNIQUE``, ``FOREIGN KEY ... REFERENCES``, ``CHECK``);
- ``CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table (cols)``.

``--`` and ``/* */`` comments are ignored; anything else is rejected.

The model is normalized so equal schemas compare equal: unquoted identifiers
are lower-cased, types are upper-cased with common aliases folded (``INT`` to
``INTEGER``, ``DECIMAL`` to ``NUMERIC``...), inline column constraints become
table constraints, primary-key columns are ``NOT NULL`` and unnamed
constraints get PostgreSQL-style names (``users_pkey``, ``orders_user_id_fkey``).

Constructing a :class:`Schema` validates it and raises
:class:`SchemaValidationError` (with a machine-readable ``code``) for
duplicate tables, columns, constraints or indexes, references to unknown
columns or tables, and invalid foreign-key targets. Only the Python standard
library is used.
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
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "normalize_type",
    "parse_schema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY, CHECK)

_CONSTRAINT_SUFFIXES = {PRIMARY_KEY: "pkey", UNIQUE: "key", FOREIGN_KEY: "fkey", CHECK: "check"}
_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT2": "SMALLINT",
    "INT4": "INTEGER",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "DECIMAL": "NUMERIC",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "TIMESTAMP WITHOUT TIME ZONE": "TIMESTAMP",
    "TIMESTAMP WITH TIME ZONE": "TIMESTAMPTZ",
}
_COLUMN_KEYWORDS = frozenset({"CONSTRAINT", "NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK"})
_TABLE_CONSTRAINT_KEYWORDS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"})
_FK_ACTIONS = (("SET", "NULL"), ("SET", "DEFAULT"), ("NO", "ACTION"), ("CASCADE",), ("RESTRICT",))
_QUOTES = {"'": "'", '"': '"', "`": "`", "[": "]"}
_WORD_STOP = frozenset("(),'\"`[")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_$.]*")


class SchemaValidationError(ValueError):
    """Raised when DDL cannot be parsed or describes an invalid schema."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class Constraint:
    """A table constraint; ``ref_*`` and ``actions`` apply to foreign keys only."""

    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    expression: str | None = None
    actions: str | None = None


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


@dataclass(frozen=True)
class Schema:
    """A validated set of tables and indexes, each sorted by name."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def __post_init__(self) -> None:
        _validate(self.tables, self.indexes)
        object.__setattr__(self, "tables", tuple(sorted(self.tables, key=lambda table: table.name)))
        object.__setattr__(self, "indexes", tuple(sorted(self.indexes, key=lambda index: index.name)))

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)


def normalize_type(text: str) -> str:
    """Upper-case a column type, collapse whitespace and fold common aliases."""
    text = re.sub(r"\s*([(),])\s*", r"\1", " ".join(text.upper().split()))
    base, _, rest = text.partition("(")
    base = _TYPE_ALIASES.get(base.strip(), base.strip())
    return f"{base}({rest}" if rest else base


def parse_schema(ddl: str) -> Schema:
    """Parse a DDL script into a validated :class:`Schema`."""
    tables: list[Table] = []
    indexes: list[Index] = []
    for statement in _split_statements(ddl):
        cursor = _Cursor(_tokenize(statement), statement)
        if cursor.accept("CREATE", "TABLE"):
            tables.append(_parse_table(cursor))
        elif cursor.accept("CREATE", "INDEX"):
            indexes.append(_parse_index(cursor, unique=False))
        elif cursor.accept("CREATE", "UNIQUE", "INDEX"):
            indexes.append(_parse_index(cursor, unique=True))
        else:
            raise _parse_error(f"unsupported statement {statement[:60]!r}")
        cursor.expect_end()
    return Schema(tuple(tables), tuple(indexes))


def _parse_error(message: str) -> SchemaValidationError:
    return SchemaValidationError("parse_error", message)


@dataclass(frozen=True)
class _Token:
    kind: str  # "word", "ident", "string", "group" or "comma"
    text: str

    @property
    def keyword(self) -> str:
        return self.text.upper() if self.kind == "word" else ""


class _Cursor:
    def __init__(self, tokens: list[_Token], context: str) -> None:
        self.tokens = tokens
        self.pos = 0
        self.context = " ".join(context.split())[:60]

    def peek(self) -> _Token | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def done(self) -> bool:
        return self.pos >= len(self.tokens)

    def next(self, expected: str) -> _Token:
        token = self.peek()
        if token is None:
            raise _parse_error(f"expected {expected} in {self.context!r}")
        self.pos += 1
        return token

    def accept(self, *keywords: str) -> bool:
        window = self.tokens[self.pos : self.pos + len(keywords)]
        if [token.keyword for token in window] != list(keywords):
            return False
        self.pos += len(keywords)
        return True

    def expect(self, *keywords: str) -> None:
        if not self.accept(*keywords):
            raise _parse_error(f"expected {' '.join(keywords)} in {self.context!r}")

    def expect_group(self, expected: str) -> _Token:
        token = self.next(expected)
        if token.kind != "group":
            raise _parse_error(f"expected parenthesized {expected}, got {token.text!r} in {self.context!r}")
        return token

    def expect_end(self) -> None:
        token = self.peek()
        if token is not None:
            raise _parse_error(f"unexpected {token.text!r} in {self.context!r}")


def _quote_end(text: str, start: int) -> int:
    closer = _QUOTES[text[start]]
    i = start + 1
    while i < len(text):
        if text[i] == closer:
            if closer != "]" and text[i + 1 : i + 2] == closer:
                i += 2
                continue
            return i + 1
        i += 1
    raise _parse_error(f"unterminated quote starting at {text[start:start + 20]!r}")


def _split_statements(ddl: str) -> list[str]:
    statements: list[str] = []
    buffer: list[str] = []
    depth = 0
    i = 0
    while i < len(ddl):
        char = ddl[i]
        if ddl.startswith("--", i):
            end = ddl.find("\n", i)
            i = len(ddl) if end == -1 else end
            continue
        if ddl.startswith("/*", i):
            end = ddl.find("*/", i + 2)
            if end == -1:
                raise _parse_error("unterminated block comment")
            buffer.append(" ")
            i = end + 2
            continue
        if char in _QUOTES:
            end = _quote_end(ddl, i)
            buffer.append(ddl[i:end])
            i = end
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise _parse_error("unbalanced ')'")
        elif char == ";" and depth == 0:
            statements.append("".join(buffer))
            buffer = []
            i += 1
            continue
        buffer.append(char)
        i += 1
    if depth:
        raise _parse_error("unbalanced '('")
    statements.append("".join(buffer))
    return [statement.strip() for statement in statements if statement.strip()]


def _group_end(text: str, start: int) -> int:
    depth = 0
    i = start
    while i < len(text):
        char = text[i]
        if char in _QUOTES:
            i = _quote_end(text, i)
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise _parse_error("unbalanced '('")


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    while i < len(text):
        char = text[i]
        if char.isspace():
            i += 1
        elif char == ",":
            tokens.append(_Token("comma", ","))
            i += 1
        elif char == "(":
            end = _group_end(text, i)
            tokens.append(_Token("group", text[i:end]))
            i = end
        elif char == ")":
            raise _parse_error("unbalanced ')'")
        elif char == "'":
            end = _quote_end(text, i)
            tokens.append(_Token("string", text[i:end]))
            i = end
        elif char in _QUOTES:
            end = _quote_end(text, i)
            closer = _QUOTES[char]
            name = text[i + 1 : end - 1]
            tokens.append(_Token("ident", name if closer == "]" else name.replace(closer * 2, closer)))
            i = end
        else:
            end = i
            while end < len(text) and not text[end].isspace() and text[end] not in _WORD_STOP:
                end += 1
            tokens.append(_Token("word", text[i:end]))
            i = end
    return tokens


def _ident(token: _Token) -> str:
    if token.kind == "ident" and token.text:
        return token.text
    if token.kind == "word" and _IDENT_RE.fullmatch(token.text):
        return token.text.lower()
    raise _parse_error(f"expected identifier, got {token.text!r}")


def _join(tokens: list[_Token]) -> str:
    """Join tokens back into SQL text, upper-casing bare words."""
    parts: list[str] = []
    for token in tokens:
        if token.kind == "group" and parts:
            parts[-1] += " ".join(token.text.split())
        else:
            parts.append(token.keyword or " ".join(token.text.split()))
    return " ".join(parts)


def _split_items(group: _Token) -> list[list[_Token]]:
    items: list[list[_Token]] = [[]]
    for token in _tokenize(group.text[1:-1]):
        if token.kind == "comma":
            items.append([])
        else:
            items[-1].append(token)
    if any(not item for item in items):
        raise _parse_error(f"empty item in {group.text[:60]!r}")
    return items


def _column_list(group: _Token) -> tuple[str, ...]:
    names = []
    for item in _split_items(group):
        if len(item) != 1:
            raise _parse_error(f"expected a column name, got {_join(item)!r}")
        names.append(_ident(item[0]))
    return tuple(names)


def _expression(group: _Token) -> str:
    return " ".join(group.text[1:-1].split())


def _parse_table(cursor: _Cursor) -> Table:
    cursor.accept("IF", "NOT", "EXISTS")
    name = _ident(cursor.next("table name"))
    body = cursor.expect_group("column list")
    columns: list[Column] = []
    constraints: list[Constraint] = []
    for item in _split_items(body):
        item_cursor = _Cursor(item, f"{name}: {_join(item)}")
        if item[0].keyword in _TABLE_CONSTRAINT_KEYWORDS:
            constraints.append(_parse_table_constraint(item_cursor))
        else:
            column, inline = _parse_column(item_cursor)
            columns.append(column)
            constraints.extend(inline)
        item_cursor.expect_end()
    key_columns = {column for c in constraints if c.kind == PRIMARY_KEY for column in c.columns}
    columns = [replace(column, nullable=False) if column.name in key_columns else column for column in columns]
    return Table(name, tuple(columns), _name_constraints(name, constraints))


def _parse_column(cursor: _Cursor) -> tuple[Column, list[Constraint]]:
    name = _ident(cursor.next("column name"))
    type_tokens: list[_Token] = []
    while (token := cursor.peek()) is not None and token.keyword not in _COLUMN_KEYWORDS:
        type_tokens.append(cursor.next("column type"))
    if not type_tokens:
        raise _parse_error(f"column {name!r} has no type")
    nullable = True
    default: str | None = None
    constraints: list[Constraint] = []
    constraint_name = ""
    while not cursor.done():
        if cursor.accept("CONSTRAINT"):
            constraint_name = _ident(cursor.next("constraint name"))
            continue
        if cursor.accept("NOT", "NULL"):
            nullable = False
        elif cursor.accept("NULL"):
            nullable = True
        elif cursor.accept("DEFAULT"):
            default = _parse_default(cursor)
        elif cursor.accept("PRIMARY", "KEY"):
            constraints.append(Constraint(constraint_name, PRIMARY_KEY, (name,)))
        elif cursor.accept("UNIQUE"):
            constraints.append(Constraint(constraint_name, UNIQUE, (name,)))
        elif cursor.accept("REFERENCES"):
            constraints.append(_parse_references(cursor, constraint_name, (name,)))
        elif cursor.accept("CHECK"):
            expression = _expression(cursor.expect_group("CHECK expression"))
            constraints.append(Constraint(constraint_name, CHECK, (name,), expression=expression))
        else:
            cursor.expect_end()
        constraint_name = ""
    return Column(name, normalize_type(_join(type_tokens)), nullable, default), constraints


def _parse_default(cursor: _Cursor) -> str | None:
    tokens = [cursor.next("default value")]
    while (token := cursor.peek()) is not None and token.keyword not in _COLUMN_KEYWORDS:
        tokens.append(cursor.next("default value"))
    value = _join(tokens)
    return None if value == "NULL" else value


def _parse_references(cursor: _Cursor, name: str, columns: tuple[str, ...]) -> Constraint:
    ref_table = _ident(cursor.next("referenced table"))
    ref_columns = _column_list(cursor.expect_group(f"columns referenced in {ref_table!r}"))
    actions: list[str] = []
    while cursor.accept("ON"):
        event = cursor.next("DELETE or UPDATE").keyword
        if event not in ("DELETE", "UPDATE"):
            raise _parse_error(f"expected ON DELETE or ON UPDATE in {cursor.context!r}")
        action = next((words for words in _FK_ACTIONS if cursor.accept(*words)), None)
        if action is None:
            raise _parse_error(f"unknown ON {event} action in {cursor.context!r}")
        actions.append(f"ON {event} {' '.join(action)}")
    return Constraint(name, FOREIGN_KEY, columns, ref_table, ref_columns, actions=" ".join(actions) or None)


def _parse_table_constraint(cursor: _Cursor) -> Constraint:
    name = _ident(cursor.next("constraint name")) if cursor.accept("CONSTRAINT") else ""
    if cursor.accept("PRIMARY", "KEY"):
        return Constraint(name, PRIMARY_KEY, _column_list(cursor.expect_group("primary key columns")))
    if cursor.accept("UNIQUE"):
        return Constraint(name, UNIQUE, _column_list(cursor.expect_group("unique columns")))
    if cursor.accept("FOREIGN", "KEY"):
        columns = _column_list(cursor.expect_group("foreign key columns"))
        cursor.expect("REFERENCES")
        return _parse_references(cursor, name, columns)
    if cursor.accept("CHECK"):
        return Constraint(name, CHECK, expression=_expression(cursor.expect_group("CHECK expression")))
    raise _parse_error(f"expected a table constraint in {cursor.context!r}")


def _parse_index(cursor: _Cursor, unique: bool) -> Index:
    cursor.accept("IF", "NOT", "EXISTS")
    name = _ident(cursor.next("index name"))
    cursor.expect("ON")
    table = _ident(cursor.next("indexed table"))
    return Index(name, table, _column_list(cursor.expect_group("index columns")), unique)


def _name_constraints(table: str, constraints: list[Constraint]) -> tuple[Constraint, ...]:
    taken = {constraint.name for constraint in constraints if constraint.name}
    named: list[Constraint] = []
    for constraint in constraints:
        if not constraint.name:
            suffix = _CONSTRAINT_SUFFIXES[constraint.kind]
            parts = [table] if constraint.kind == PRIMARY_KEY else [table, *constraint.columns]
            base = "_".join([*parts, suffix])
            candidate, counter = base, 1
            while candidate in taken:
                candidate, counter = f"{base}{counter}", counter + 1
            taken.add(candidate)
            constraint = replace(constraint, name=candidate)
        named.append(constraint)
    return tuple(named)


def _validate(tables: tuple[Table, ...], indexes: tuple[Index, ...]) -> None:
    by_name: dict[str, Table] = {}
    for table in tables:
        if table.name in by_name:
            raise SchemaValidationError("duplicate_table", f"table {table.name!r} is defined more than once")
        by_name[table.name] = table
        _validate_table(table)
    for table in tables:
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                _validate_foreign_key(table, constraint, by_name, indexes)
    index_names: set[str] = set()
    for index in indexes:
        if index.name in index_names:
            raise SchemaValidationError("duplicate_index", f"index {index.name!r} is defined more than once")
        index_names.add(index.name)
        target = by_name.get(index.table)
        if target is None:
            raise SchemaValidationError("unknown_table", f"index {index.name!r} is on unknown table {index.table!r}")
        _require_columns(target, index.columns, f"index {index.name!r}")


def _validate_table(table: Table) -> None:
    seen: set[str] = set()
    for column in table.columns:
        if column.name in seen:
            raise SchemaValidationError(
                "duplicate_column", f"column {column.name!r} is defined more than once in table {table.name!r}"
            )
        seen.add(column.name)
    constraint_names: set[str] = set()
    for constraint in table.constraints:
        if constraint.name in constraint_names:
            raise SchemaValidationError(
                "duplicate_constraint", f"constraint {constraint.name!r} is defined more than once in {table.name!r}"
            )
        constraint_names.add(constraint.name)
        _require_columns(table, constraint.columns, f"constraint {constraint.name!r}")
    if sum(constraint.kind == PRIMARY_KEY for constraint in table.constraints) > 1:
        raise SchemaValidationError("duplicate_primary_key", f"table {table.name!r} has more than one primary key")


def _require_columns(table: Table, columns: tuple[str, ...], owner: str) -> None:
    missing = [column for column in columns if table.column(column) is None]
    if missing:
        raise SchemaValidationError(
            "unknown_column", f"{owner} uses unknown column(s) {', '.join(missing)} of table {table.name!r}"
        )


def _validate_foreign_key(
    table: Table, constraint: Constraint, by_name: dict[str, Table], indexes: tuple[Index, ...]
) -> None:
    label = f"foreign key {constraint.name!r} on {table.name!r}"
    target = by_name.get(constraint.ref_table or "")
    if target is None:
        raise SchemaValidationError("invalid_foreign_key", f"{label} references unknown table {constraint.ref_table!r}")
    if len(constraint.columns) != len(constraint.ref_columns):
        raise SchemaValidationError("invalid_foreign_key", f"{label} has mismatched column counts")
    missing = [column for column in constraint.ref_columns if target.column(column) is None]
    if missing:
        raise SchemaValidationError(
            "invalid_foreign_key", f"{label} references unknown column(s) {', '.join(missing)} of {target.name!r}"
        )
    unique_keys = {frozenset(c.columns) for c in target.constraints if c.kind in (PRIMARY_KEY, UNIQUE)}
    unique_keys |= {frozenset(index.columns) for index in indexes if index.unique and index.table == target.name}
    if frozenset(constraint.ref_columns) not in unique_keys:
        raise SchemaValidationError(
            "invalid_foreign_key", f"{label} target columns are not a primary key or unique key of {target.name!r}"
        )
