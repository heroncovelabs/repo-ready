"""Structured DDL parser and normalized schema model.

:func:`parse_schema` reads a subset of SQL DDL and returns a validated
:class:`Schema`. Supported statements (separated by ``;``, with ``--`` and
``/* */`` comments ignored):

- ``CREATE TABLE [IF NOT EXISTS] name (...)`` with column definitions
  (``NOT NULL``, ``NULL``, ``DEFAULT expr``, ``PRIMARY KEY``, ``UNIQUE``,
  ``CHECK (expr)``, ``REFERENCES table [(columns)] [ON DELETE|UPDATE action]``,
  each optionally named with ``CONSTRAINT name``) and table constraints
  (``PRIMARY KEY``, ``UNIQUE``, ``CHECK``, ``FOREIGN KEY ... REFERENCES ...``);
- ``CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table (columns)``.

Anything else is rejected with a :class:`SchemaValidationError` whose ``code``
is ``"syntax"``, so unknown input fails closed instead of being skipped.

The model is normalized: bare identifiers are lower-cased (quoted identifiers
keep their case), type names are upper-cased with common aliases folded
(``INT`` -> ``INTEGER``, ``BOOL`` -> ``BOOLEAN`` ...), primary-key columns are
``NOT NULL``, unnamed constraints get PostgreSQL-style names (``users_pkey``,
``users_email_key``, ``orders_user_id_fkey``, ``users_check_1``) and a
``REFERENCES`` clause without columns points at the target's primary key.

Constructing a :class:`Schema` always validates it; violations raise
:class:`SchemaValidationError` with one of the codes in
:data:`VALIDATION_CODES`. Only the Python standard library is used.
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
    "VALIDATION_CODES",
    "Column",
    "Constraint",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "parse_schema",
    "quote_identifier",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY, CHECK)

VALIDATION_CODES = (
    "syntax",
    "empty_table",
    "duplicate_table",
    "duplicate_column",
    "duplicate_constraint",
    "duplicate_primary_key",
    "duplicate_index",
    "unknown_table",
    "unknown_column",
    "invalid_foreign_key",
)

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT2": "SMALLINT",
    "INT4": "INTEGER",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
    "DECIMAL": "NUMERIC",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
}

# Words that end a column's type and start one of its clauses.
_COLUMN_KEYWORDS = frozenset(
    {"CONSTRAINT", "NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "CHECK", "REFERENCES", "COLLATE", "GENERATED"}
)
_TABLE_CONSTRAINT_STARTS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "CHECK", "FOREIGN"})
_FK_ACTIONS = frozenset({"CASCADE", "RESTRICT", "NO ACTION", "SET NULL", "SET DEFAULT"})
_BARE_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")
_PLAIN_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]*")


class SchemaValidationError(ValueError):
    """The DDL is malformed or describes an invalid schema; ``code`` names the rule."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Column:
    """A column; ``type`` is normalized and ``default`` is the raw expression or ``None``."""

    name: str
    type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class Constraint:
    """A table constraint of one of :data:`CONSTRAINT_KINDS`.

    ``ref_table``, ``ref_columns`` and ``actions`` (such as
    ``"ON DELETE CASCADE"``) apply to foreign keys only; ``expression`` (with
    its surrounding parentheses) applies to checks only.
    """

    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()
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

    def constraint(self, name: str) -> Constraint | None:
        return next((constraint for constraint in self.constraints if constraint.name == name), None)

    @property
    def primary_key(self) -> Constraint | None:
        return next((c for c in self.constraints if c.kind == PRIMARY_KEY), None)


@dataclass(frozen=True)
class Schema:
    """A validated set of tables and indexes, each kept sorted by name."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def __post_init__(self) -> None:
        _validate(self.tables, self.indexes)
        object.__setattr__(self, "tables", tuple(sorted(self.tables, key=lambda table: table.name)))
        object.__setattr__(self, "indexes", tuple(sorted(self.indexes, key=lambda index: index.name)))

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)

    def index(self, name: str) -> Index | None:
        return next((index for index in self.indexes if index.name == name), None)


def quote_identifier(name: str) -> str:
    """Render ``name`` bare when it is a plain lower-case identifier, else double-quoted."""
    if _PLAIN_IDENTIFIER.fullmatch(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def parse_schema(ddl: str) -> Schema:
    """Parse ``ddl`` into a validated :class:`Schema`."""
    tables: list[Table] = []
    indexes: list[Index] = []
    for statement in _split_statements(ddl):
        tokens = _tokenize(statement)
        words = [token.upper() for token in tokens[:3]]
        if words[:2] == ["CREATE", "TABLE"]:
            tables.append(_parse_table(tokens[2:]))
        elif words[:2] == ["CREATE", "INDEX"]:
            indexes.append(_parse_index(tokens[2:], unique=False))
        elif words == ["CREATE", "UNIQUE", "INDEX"]:
            indexes.append(_parse_index(tokens[3:], unique=True))
        else:
            raise SchemaValidationError("syntax", f"unsupported statement: {' '.join(statement.split())[:60]!r}")
    by_name = {table.name: table for table in tables}
    return Schema(tuple(_resolve_references(table, by_name) for table in tables), tuple(indexes))


# Validation


def _validate(tables: tuple[Table, ...], indexes: tuple[Index, ...]) -> None:
    by_name: dict[str, Table] = {}
    for table in tables:
        if table.name in by_name:
            raise SchemaValidationError("duplicate_table", f"table {table.name!r} is defined more than once")
        by_name[table.name] = table
        _validate_table(table)
    index_names: set[str] = set()
    for index in indexes:
        if index.name in index_names:
            raise SchemaValidationError("duplicate_index", f"index {index.name!r} is defined more than once")
        index_names.add(index.name)
        table = by_name.get(index.table)
        if table is None:
            raise SchemaValidationError("unknown_table", f"index {index.name!r} is on unknown table {index.table!r}")
        _require_columns(table, index.columns, f"index {index.name!r}")
    for table in tables:
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                _validate_foreign_key(table, constraint, by_name, indexes)


def _validate_table(table: Table) -> None:
    if not table.columns:
        raise SchemaValidationError("empty_table", f"table {table.name!r} has no columns")
    column_names: set[str] = set()
    for column in table.columns:
        if column.name in column_names:
            raise SchemaValidationError(
                "duplicate_column", f"column {column.name!r} is defined more than once in table {table.name!r}"
            )
        column_names.add(column.name)
    if sum(constraint.kind == PRIMARY_KEY for constraint in table.constraints) > 1:
        raise SchemaValidationError("duplicate_primary_key", f"table {table.name!r} declares more than one primary key")
    constraint_names: set[str] = set()
    for constraint in table.constraints:
        if constraint.kind not in CONSTRAINT_KINDS:
            raise SchemaValidationError("syntax", f"constraint {constraint.name!r} has unknown kind {constraint.kind!r}")
        if constraint.name in constraint_names:
            raise SchemaValidationError(
                "duplicate_constraint",
                f"constraint {constraint.name!r} is defined more than once in table {table.name!r}",
            )
        constraint_names.add(constraint.name)
        _require_columns(table, constraint.columns, f"constraint {constraint.name!r}")


def _require_columns(table: Table, columns: tuple[str, ...], owner: str) -> None:
    for name in columns:
        if table.column(name) is None:
            raise SchemaValidationError("unknown_column", f"{owner} uses unknown column {table.name}.{name}")


def _validate_foreign_key(
    table: Table, foreign_key: Constraint, tables: dict[str, Table], indexes: tuple[Index, ...]
) -> None:
    label = f"foreign key {foreign_key.name!r} on table {table.name!r}"
    target = tables.get(foreign_key.ref_table or "")
    if target is None:
        raise SchemaValidationError("invalid_foreign_key", f"{label} references unknown table {foreign_key.ref_table!r}")
    if not foreign_key.ref_columns:
        raise SchemaValidationError("invalid_foreign_key", f"{label} names no referenced columns")
    if len(foreign_key.ref_columns) != len(foreign_key.columns):
        raise SchemaValidationError("invalid_foreign_key", f"{label} has mismatched column counts")
    for name in foreign_key.ref_columns:
        if target.column(name) is None:
            raise SchemaValidationError("invalid_foreign_key", f"{label} references unknown column {target.name}.{name}")
    keys = {frozenset(c.columns) for c in target.constraints if c.kind in (PRIMARY_KEY, UNIQUE)}
    keys |= {frozenset(index.columns) for index in indexes if index.table == target.name and index.unique}
    if frozenset(foreign_key.ref_columns) not in keys:
        raise SchemaValidationError(
            "invalid_foreign_key", f"{label} must reference a primary key or unique key of table {target.name!r}"
        )


def _resolve_references(table: Table, tables: dict[str, Table]) -> Table:
    """Point ``REFERENCES target`` clauses without columns at the target's primary key."""
    constraints = []
    for constraint in table.constraints:
        target = tables.get(constraint.ref_table or "")
        if constraint.kind == FOREIGN_KEY and not constraint.ref_columns and target and target.primary_key:
            constraint = replace(constraint, ref_columns=target.primary_key.columns)
        constraints.append(constraint)
    return replace(table, constraints=tuple(constraints))


# Statement parsing


def _parse_table(tokens: list[str]) -> Table:
    rest = _skip_if_not_exists(tokens)
    if len(rest) != 2 or not _is_group(rest[1]):
        raise SchemaValidationError("syntax", "expected CREATE TABLE name (...)")
    name = _identifier(rest[0])
    columns: list[Column] = []
    constraints: list[Constraint] = []
    for element in _split_group(rest[1]):
        if element[0].upper() in _TABLE_CONSTRAINT_STARTS:
            constraints.append(_parse_table_constraint(element))
        else:
            column, column_constraints = _parse_column(element)
            columns.append(column)
            constraints.extend(column_constraints)
    constraints = _name_constraints(name, constraints)
    key_columns = {c for constraint in constraints if constraint.kind == PRIMARY_KEY for c in constraint.columns}
    columns = [replace(column, nullable=False) if column.name in key_columns else column for column in columns]
    return Table(name, tuple(columns), tuple(constraints))


def _parse_index(tokens: list[str], unique: bool) -> Index:
    rest = _skip_if_not_exists(tokens)
    if len(rest) != 4 or rest[1].upper() != "ON" or not _is_group(rest[3]):
        raise SchemaValidationError("syntax", "expected CREATE [UNIQUE] INDEX name ON table (columns)")
    return Index(_identifier(rest[0]), _identifier(rest[2]), _identifier_list(rest[3]), unique)


def _parse_column(element: list[str]) -> tuple[Column, list[Constraint]]:
    name = _identifier(element[0])
    i = 1
    while i < len(element) and element[i].upper() not in _COLUMN_KEYWORDS:
        i += 1
    if i == 1:
        raise SchemaValidationError("syntax", f"column {name!r} has no type")
    column = Column(name, _normalize_type(element[1:i]))
    constraints: list[Constraint] = []
    constraint_name = ""
    while i < len(element):
        word = element[i].upper()
        if word == "CONSTRAINT":
            constraint_name = _identifier(_token_at(element, i + 1))
            i += 2
            continue
        if word == "NOT" and _upper_at(element, i + 1) == "NULL":
            column = replace(column, nullable=False)
            i += 2
        elif word == "NULL":
            i += 1
        elif word == "DEFAULT":
            end = i + 2
            while end < len(element) and element[end].upper() not in _COLUMN_KEYWORDS:
                end += 1
            column = replace(column, default=_join_expression(element[i + 1 : end]))
            if column.default == "":
                raise SchemaValidationError("syntax", f"column {name!r} has an empty DEFAULT")
            i = end
        elif word == "PRIMARY" and _upper_at(element, i + 1) == "KEY":
            constraints.append(Constraint(constraint_name, PRIMARY_KEY, (name,)))
            i += 2
        elif word == "UNIQUE":
            constraints.append(Constraint(constraint_name, UNIQUE, (name,)))
            i += 1
        elif word == "CHECK":
            constraints.append(Constraint(constraint_name, CHECK, expression=_check_expression(element, i + 1)))
            i += 2
        elif word == "REFERENCES":
            foreign_key, i = _parse_references(element, i + 1, constraint_name, (name,))
            constraints.append(foreign_key)
        else:
            raise SchemaValidationError("syntax", f"unsupported clause {element[i]!r} in column {name!r}")
        constraint_name = ""
    return column, constraints


def _parse_table_constraint(element: list[str]) -> Constraint:
    name = ""
    i = 0
    if element[0].upper() == "CONSTRAINT":
        name = _identifier(_token_at(element, 1))
        i = 2
    word = _upper_at(element, i)
    if word == "PRIMARY" and _upper_at(element, i + 1) == "KEY":
        constraint, end = Constraint(name, PRIMARY_KEY, _identifier_list(_token_at(element, i + 2))), i + 3
    elif word == "UNIQUE":
        constraint, end = Constraint(name, UNIQUE, _identifier_list(_token_at(element, i + 1))), i + 2
    elif word == "CHECK":
        constraint, end = Constraint(name, CHECK, expression=_check_expression(element, i + 1)), i + 2
    elif word == "FOREIGN" and _upper_at(element, i + 1) == "KEY" and _upper_at(element, i + 3) == "REFERENCES":
        columns = _identifier_list(_token_at(element, i + 2))
        constraint, end = _parse_references(element, i + 4, name, columns)
    else:
        raise SchemaValidationError("syntax", f"unsupported table constraint: {' '.join(element)!r}")
    if end != len(element):
        raise SchemaValidationError("syntax", f"unexpected {element[end]!r} after constraint")
    return constraint


def _parse_references(element: list[str], i: int, name: str, columns: tuple[str, ...]) -> tuple[Constraint, int]:
    """Parse ``table [(columns)] [ON DELETE|UPDATE action]...`` starting at token ``i``."""
    ref_table = _identifier(_token_at(element, i))
    i += 1
    ref_columns: tuple[str, ...] = ()
    if i < len(element) and _is_group(element[i]):
        ref_columns = _identifier_list(element[i])
        i += 1
    actions: list[str] = []
    while _upper_at(element, i) == "ON":
        event = _upper_at(element, i + 1)
        action = _upper_at(element, i + 2)
        width = 3
        if action in ("SET", "NO"):
            action = f"{action} {_upper_at(element, i + 3)}"
            width = 4
        if event not in ("DELETE", "UPDATE") or action not in _FK_ACTIONS:
            raise SchemaValidationError("syntax", f"unsupported foreign key action: ON {event} {action}")
        actions.append(f"ON {event} {action}")
        i += width
    return Constraint(name, FOREIGN_KEY, columns, ref_table, ref_columns, tuple(actions)), i


def _name_constraints(table: str, constraints: list[Constraint]) -> list[Constraint]:
    named = []
    checks = 0
    for constraint in constraints:
        if constraint.kind == CHECK:
            checks += 1
        if not constraint.name:
            columns = "_".join(constraint.columns)
            default = {
                PRIMARY_KEY: f"{table}_pkey",
                UNIQUE: f"{table}_{columns}_key",
                FOREIGN_KEY: f"{table}_{columns}_fkey",
                CHECK: f"{table}_check_{checks}",
            }[constraint.kind]
            constraint = replace(constraint, name=default)
        named.append(constraint)
    return named


# Token helpers


def _identifier(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"`":
        name = token[1:-1].replace(token[0] * 2, token[0])
        if name:
            return name
    elif _BARE_IDENTIFIER.fullmatch(token):
        return token.lower()
    raise SchemaValidationError("syntax", f"invalid identifier {token!r}")


def _identifier_list(group: str) -> tuple[str, ...]:
    if not _is_group(group):
        raise SchemaValidationError("syntax", f"expected a parenthesized column list, got {group!r}")
    parts = _split_group(group)
    if any(len(part) != 1 for part in parts):
        raise SchemaValidationError("syntax", f"expected plain column names in {group!r}")
    return tuple(_identifier(part[0]) for part in parts)


def _check_expression(element: list[str], i: int) -> str:
    group = _token_at(element, i)
    if not _is_group(group):
        raise SchemaValidationError("syntax", "CHECK needs a parenthesized expression")
    return " ".join(group.split())


def _normalize_type(tokens: list[str]) -> str:
    split = next((i for i, token in enumerate(tokens) if _is_group(token)), len(tokens))
    base = " ".join(token.upper() for token in tokens[:split])
    text = _TYPE_ALIASES.get(base, base)
    for token in tokens[split:]:
        text += re.sub(r"\s+", "", token) if _is_group(token) else " " + token.upper()
    return text


def _join_expression(tokens: list[str]) -> str:
    parts: list[str] = []
    for token in tokens:
        if _is_group(token) and parts:
            parts[-1] += " ".join(token.split())
        else:
            parts.append(" ".join(token.split()) if _is_group(token) else token)
    return " ".join(parts)


def _is_group(token: str) -> bool:
    return token.startswith("(")


def _token_at(tokens: list[str], i: int) -> str:
    if i >= len(tokens):
        raise SchemaValidationError("syntax", f"unexpected end of definition: {' '.join(tokens)!r}")
    return tokens[i]


def _upper_at(tokens: list[str], i: int) -> str:
    return tokens[i].upper() if i < len(tokens) else ""


def _skip_if_not_exists(tokens: list[str]) -> list[str]:
    if [token.upper() for token in tokens[:3]] == ["IF", "NOT", "EXISTS"]:
        return tokens[3:]
    return tokens


# Lexing


def _split_statements(ddl: str) -> list[str]:
    """Split ``ddl`` on top-level ``;`` and drop comments, respecting quotes."""
    statements: list[str] = []
    buffer: list[str] = []
    i = 0
    while i < len(ddl):
        if ddl[i] in "'\"`":
            end = _quoted_end(ddl, i)
            buffer.append(ddl[i:end])
            i = end
        elif ddl.startswith("--", i):
            newline = ddl.find("\n", i)
            i = len(ddl) if newline == -1 else newline
            buffer.append(" ")
        elif ddl.startswith("/*", i):
            close = ddl.find("*/", i + 2)
            if close == -1:
                raise SchemaValidationError("syntax", "unterminated block comment")
            i = close + 2
            buffer.append(" ")
        elif ddl[i] == ";":
            statements.append("".join(buffer))
            buffer = []
            i += 1
        else:
            buffer.append(ddl[i])
            i += 1
    statements.append("".join(buffer))
    return [statement.strip() for statement in statements if statement.strip()]


def _tokenize(text: str) -> list[str]:
    """Split ``text`` into words, quoted tokens, ``,`` and whole parenthesized groups."""
    tokens: list[str] = []
    i = 0
    while i < len(text):
        char = text[i]
        if char.isspace():
            i += 1
            continue
        if char in "'\"`":
            end = _quoted_end(text, i)
        elif char == "(":
            end = _group_end(text, i)
        elif char == ")":
            raise SchemaValidationError("syntax", "unbalanced ')'")
        elif char == ",":
            end = i + 1
        else:
            end = i
            while end < len(text) and not text[end].isspace() and text[end] not in "(),'\"`":
                end += 1
        tokens.append(text[i:end])
        i = end
    return tokens


def _split_group(group: str) -> list[list[str]]:
    """Split the inside of a parenthesized group into comma-separated token lists."""
    elements: list[list[str]] = [[]]
    for token in _tokenize(group[1:-1]):
        if token == ",":
            elements.append([])
        else:
            elements[-1].append(token)
    if any(not element for element in elements):
        raise SchemaValidationError("syntax", f"empty element in {' '.join(group.split())!r}")
    return elements


def _quoted_end(text: str, start: int) -> int:
    quote = text[start]
    i = start + 1
    while i < len(text):
        if text[i] == quote:
            if text.startswith(quote, i + 1):
                i += 2
                continue
            return i + 1
        i += 1
    raise SchemaValidationError("syntax", f"unterminated quoted text starting at {text[start:start + 20]!r}")


def _group_end(text: str, start: int) -> int:
    depth = 0
    i = start
    while i < len(text):
        char = text[i]
        if char in "'\"`":
            i = _quoted_end(text, i)
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise SchemaValidationError("syntax", "unbalanced '('")
