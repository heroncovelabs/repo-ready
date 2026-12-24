"""Parse ``CREATE TABLE`` / ``CREATE INDEX`` DDL into a normalized, validated schema model.

``parse_schema`` accepts a script of semicolon-separated statements and returns
a :class:`Schema` made of :class:`Table`, :class:`Column`, :class:`Constraint`
and :class:`Index` values.  Only the standard library is used.

Normalization makes two scripts describing the same schema compare equal:

- unquoted identifiers are lower-cased, quoted ones (``"x"``, ```x```, ``[x]``)
  keep their spelling;
- column types are upper-cased with common aliases folded (``INT`` ->
  ``INTEGER``, ``DECIMAL`` -> ``NUMERIC``, ``CHARACTER VARYING`` -> ``VARCHAR``);
- inline ``PRIMARY KEY`` / ``UNIQUE`` / ``REFERENCES`` / ``CHECK`` clauses become
  table constraints, unnamed constraints get a deterministic derived name and
  primary-key columns are marked ``NOT NULL``;
- ``REFERENCES t`` without a column list targets the primary key of ``t``;
- tables, constraints and indexes are sorted by name (columns keep their
  declaration order, which ``CREATE TABLE`` needs).

Every schema is validated when it is built: duplicate table, column, index or
constraint names, references to unknown columns and invalid foreign-key
targets raise :class:`SchemaValidationError`, as does any statement the parser
does not understand, so callers never plan against a partially read schema.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"


class SchemaValidationError(ValueError):
    """Raised when DDL cannot be parsed or describes an inconsistent schema.

    ``code`` is a stable machine-readable reason, one of ``parse_error``,
    ``unsupported_statement``, ``duplicate_table``, ``duplicate_column``,
    ``duplicate_index``, ``duplicate_constraint``, ``multiple_primary_keys``,
    ``unknown_table``, ``unknown_column`` or ``invalid_foreign_key``.
    """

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

    def to_sql(self) -> str:
        parts = [quote_identifier(self.name), self.data_type]
        if not self.nullable:
            parts.append("NOT NULL")
        if self.default is not None:
            parts.append(f"DEFAULT {self.default}")
        return " ".join(parts)


@dataclass(frozen=True)
class Constraint:
    """A table constraint; ``kind`` is one of the module-level kind constants."""

    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None

    def to_sql(self) -> str:
        prefix = f"CONSTRAINT {quote_identifier(self.name)}"
        if self.kind == CHECK:
            return f"{prefix} CHECK ({self.expression})"
        columns = _identifier_list(self.columns)
        if self.kind == PRIMARY_KEY:
            return f"{prefix} PRIMARY KEY {columns}"
        if self.kind == UNIQUE:
            return f"{prefix} UNIQUE {columns}"
        sql = f"{prefix} FOREIGN KEY {columns} REFERENCES {quote_identifier(self.ref_table or '')} "
        sql += _identifier_list(self.ref_columns)
        if self.on_delete:
            sql += f" ON DELETE {self.on_delete}"
        if self.on_update:
            sql += f" ON UPDATE {self.on_update}"
        return sql


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False

    def to_sql(self) -> str:
        keyword = "CREATE UNIQUE INDEX" if self.unique else "CREATE INDEX"
        return (
            f"{keyword} {quote_identifier(self.name)} ON {quote_identifier(self.table)} "
            f"{_identifier_list(self.columns)};"
        )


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
    """A validated schema; construction raises :class:`SchemaValidationError` if inconsistent."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def __post_init__(self) -> None:
        validate_schema(self)

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)

    def index(self, name: str) -> Index | None:
        return next((index for index in self.indexes if index.name == name), None)


def quote_identifier(name: str) -> str:
    """Return ``name`` bare when it is a plain lower-case identifier, double-quoted otherwise."""
    if re.fullmatch(r"[a-z_][a-z0-9_]*", name):
        return name
    return '"' + name.replace('"', '""') + '"'


_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT2": "SMALLINT",
    "INT4": "INTEGER",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "DECIMAL": "NUMERIC",
    "CHARACTER": "CHAR",
    "CHARACTER VARYING": "VARCHAR",
    "TIMESTAMP WITHOUT TIME ZONE": "TIMESTAMP",
    "TIMESTAMP WITH TIME ZONE": "TIMESTAMPTZ",
}


def normalize_type(raw: str) -> str:
    """Upper-case ``raw``, collapse whitespace and fold common aliases (``int`` -> ``INTEGER``)."""
    text = re.sub(r"\s+", " ", raw.strip()).upper()
    base, paren, rest = text.partition("(")
    base = base.strip()
    base = _TYPE_ALIASES.get(base, base)
    if not paren:
        return base
    params, _, suffix = rest.partition(")")
    normalized = f"{base}({', '.join(part.strip() for part in params.split(','))})"
    return f"{normalized} {suffix.strip()}" if suffix.strip() else normalized


def validate_schema(schema: Schema) -> None:
    """Raise :class:`SchemaValidationError` on the first inconsistency in ``schema``."""
    tables: dict[str, Table] = {}
    for table in schema.tables:
        if table.name in tables:
            raise SchemaValidationError("duplicate_table", f"table {table.name!r} is defined more than once")
        tables[table.name] = table
        _validate_table(table)

    for table in schema.tables:
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                _validate_foreign_key(table, constraint, tables)

    index_names: set[str] = set()
    for index in schema.indexes:
        if index.name in index_names:
            raise SchemaValidationError("duplicate_index", f"index {index.name!r} is defined more than once")
        index_names.add(index.name)
        table = tables.get(index.table)
        if table is None:
            raise SchemaValidationError("unknown_table", f"index {index.name!r} targets unknown table {index.table!r}")
        _check_columns_exist(table, index.columns, f"index {index.name!r}")


def _validate_table(table: Table) -> None:
    if not table.columns:
        raise SchemaValidationError("parse_error", f"table {table.name!r} has no columns")
    seen: set[str] = set()
    for column in table.columns:
        if column.name in seen:
            raise SchemaValidationError(
                "duplicate_column", f"column {column.name!r} is defined more than once in table {table.name!r}"
            )
        seen.add(column.name)
    names: set[str] = set()
    for constraint in table.constraints:
        if constraint.name in names:
            raise SchemaValidationError(
                "duplicate_constraint", f"constraint {constraint.name!r} is defined more than once in {table.name!r}"
            )
        names.add(constraint.name)
        _check_columns_exist(table, constraint.columns, f"constraint {constraint.name!r}")
    if sum(1 for constraint in table.constraints if constraint.kind == PRIMARY_KEY) > 1:
        raise SchemaValidationError("multiple_primary_keys", f"table {table.name!r} declares more than one primary key")


def _validate_foreign_key(table: Table, constraint: Constraint, tables: dict[str, Table]) -> None:
    label = f"foreign key {constraint.name!r} on {table.name!r}"
    target = tables.get(constraint.ref_table or "")
    if target is None:
        raise SchemaValidationError("invalid_foreign_key", f"{label} references unknown table {constraint.ref_table!r}")
    if not constraint.ref_columns:
        raise SchemaValidationError(
            "invalid_foreign_key", f"{label} names no columns and {target.name!r} has no primary key"
        )
    for name in constraint.ref_columns:
        if target.column(name) is None:
            raise SchemaValidationError(
                "invalid_foreign_key", f"{label} references unknown column {target.name}.{name}"
            )
    if len(constraint.ref_columns) != len(constraint.columns):
        raise SchemaValidationError(
            "invalid_foreign_key", f"{label} maps {len(constraint.columns)} column(s) to {len(constraint.ref_columns)}"
        )


def _check_columns_exist(table: Table, columns: tuple[str, ...], label: str) -> None:
    for name in columns:
        if table.column(name) is None:
            raise SchemaValidationError("unknown_column", f"{label} uses unknown column {table.name}.{name}")


def _identifier_list(names: tuple[str, ...]) -> str:
    return "(" + ", ".join(quote_identifier(name) for name in names) + ")"


# --- parser -----------------------------------------------------------------

_TOKEN_PATTERN = re.compile(
    r"""
      (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    | (?P<quoted>"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\])
    | (?P<string>'(?:[^']|'')*')
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<number>\d+(?:\.\d+)?)
    | (?P<punct>[(),;.]|[-+*/<>=!:%|&~^]+)
    """,
    re.VERBOSE | re.DOTALL,
)

# COLLATE and GENERATED end a column type but are not supported, so they are rejected as unexpected tokens.
_COLUMN_KEYWORDS = frozenset(
    {"NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK", "CONSTRAINT", "COLLATE", "GENERATED"}
)
_TABLE_CONSTRAINT_KEYWORDS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"})
_REFERENTIAL_ACTIONS = (("SET", "NULL"), ("SET", "DEFAULT"), ("NO", "ACTION"), ("CASCADE",), ("RESTRICT",))


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str

    def is_word(self, *words: str) -> bool:
        return self.kind == "word" and self.text.upper() in words

    def is_punct(self, text: str) -> bool:
        return self.kind == "punct" and self.text == text


def parse_schema(ddl: str) -> Schema:
    """Parse ``ddl`` (``CREATE TABLE`` and ``CREATE [UNIQUE] INDEX`` statements) into a :class:`Schema`.

    Raises :class:`SchemaValidationError` for unparseable or unsupported
    statements and for any inconsistency reported by :func:`validate_schema`.
    """
    tables: list[Table] = []
    indexes: list[Index] = []
    for statement in _split_statements(_tokenize(ddl)):
        cursor = _Cursor(statement)
        cursor.expect_word("CREATE")
        if cursor.accept_word("UNIQUE"):
            cursor.expect_word("INDEX")
            indexes.append(_parse_index(cursor, unique=True))
        elif cursor.accept_word("INDEX"):
            indexes.append(_parse_index(cursor, unique=False))
        elif cursor.accept_word("TABLE"):
            tables.append(_parse_table(cursor))
        else:
            raise SchemaValidationError("unsupported_statement", f"unsupported statement: {_render(statement)}")
    return Schema(
        tables=tuple(sorted(_resolve_implicit_references(tables), key=lambda table: table.name)),
        indexes=tuple(sorted(indexes, key=lambda index: index.name)),
    )


def _tokenize(ddl: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(ddl):
        match = _TOKEN_PATTERN.match(ddl, pos)
        if match is None:
            raise SchemaValidationError("parse_error", f"unexpected character {ddl[pos]!r} at offset {pos}")
        kind, text = match.lastgroup or "", match.group()
        pos = match.end()
        if kind == "space":
            continue
        if kind == "quoted":
            text = text[1:-1].replace('""', '"') if text[0] == '"' else text[1:-1]
        tokens.append(_Token(kind, text))
    return tokens


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = [[]]
    for token in tokens:
        if token.is_punct(";"):
            statements.append([])
        else:
            statements[-1].append(token)
    return [statement for statement in statements if statement]


def _split_top_level(tokens: list[_Token]) -> list[list[_Token]]:
    items: list[list[_Token]] = [[]]
    depth = 0
    for token in tokens:
        if token.is_punct("("):
            depth += 1
        elif token.is_punct(")"):
            depth -= 1
        elif token.is_punct(",") and depth == 0:
            items.append([])
            continue
        items[-1].append(token)
    return items


def _render(tokens: list[_Token]) -> str:
    """Render expression tokens canonically: unquoted words lower-cased, tight parentheses."""
    out = ""
    previous: _Token | None = None
    for token in tokens:
        if token.kind == "quoted":
            text = quote_identifier(token.text)
        elif token.kind == "word":
            text = token.text.lower()
        else:
            text = token.text
        tight = (
            previous is None
            or previous.is_punct("(")
            or previous.is_punct(".")
            or text in (")", ",", ".")
            or (text == "(" and previous.kind in ("word", "quoted"))
        )
        out += text if tight else " " + text
        previous = token
    return out


class _Cursor:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def at_end(self) -> bool:
        return self._pos >= len(self._tokens)

    def take(self) -> _Token:
        token = self.peek()
        if token is None:
            raise SchemaValidationError("parse_error", f"unexpected end of statement: {_render(self._tokens)}")
        self._pos += 1
        return token

    def accept_word(self, *words: str) -> bool:
        token = self.peek()
        if token is not None and token.is_word(*words):
            self._pos += 1
            return True
        return False

    def expect_word(self, word: str) -> None:
        token = self.take()
        if not token.is_word(word):
            raise SchemaValidationError("parse_error", f"expected {word} but found {token.text!r}")

    def expect_punct(self, text: str) -> None:
        token = self.take()
        if not token.is_punct(text):
            raise SchemaValidationError("parse_error", f"expected {text!r} but found {token.text!r}")

    def expect_end(self) -> None:
        token = self.peek()
        if token is not None:
            raise SchemaValidationError("parse_error", f"unexpected token {token.text!r}")

    def identifier(self) -> str:
        token = self.take()
        if token.kind == "word":
            return token.text.lower()
        if token.kind == "quoted" and token.text:
            return token.text
        raise SchemaValidationError("parse_error", f"expected an identifier but found {token.text!r}")

    def parenthesized(self) -> list[_Token]:
        """Consume a balanced ``( ... )`` group and return the tokens inside it."""
        self.expect_punct("(")
        inner: list[_Token] = []
        depth = 1
        while True:
            token = self.take()
            if token.is_punct("("):
                depth += 1
            elif token.is_punct(")"):
                depth -= 1
                if depth == 0:
                    return inner
            inner.append(token)

    def identifier_list(self) -> tuple[str, ...]:
        names: list[str] = []
        for item in _split_top_level(self.parenthesized()):
            item_cursor = _Cursor(item)
            names.append(item_cursor.identifier())
            item_cursor.expect_end()
        return tuple(names)

    def take_until(self, stop_words: frozenset[str]) -> list[_Token]:
        """Consume tokens up to the next top-level keyword in ``stop_words``."""
        taken: list[_Token] = []
        depth = 0
        while (token := self.peek()) is not None:
            if depth == 0 and token.kind == "word" and token.text.upper() in stop_words:
                break
            if token.is_punct("("):
                depth += 1
            elif token.is_punct(")"):
                depth -= 1
            taken.append(self.take())
        return taken


def _parse_index(cursor: _Cursor, *, unique: bool) -> Index:
    name = cursor.identifier()
    cursor.expect_word("ON")
    table = cursor.identifier()
    columns = cursor.identifier_list()
    cursor.expect_end()
    return Index(name=name, table=table, columns=columns, unique=unique)


def _parse_table(cursor: _Cursor) -> Table:
    if cursor.accept_word("IF"):
        cursor.expect_word("NOT")
        cursor.expect_word("EXISTS")
    name = cursor.identifier()
    body = cursor.parenthesized()
    cursor.expect_end()

    columns: list[Column] = []
    constraints: list[Constraint] = []
    for item in _split_top_level(body):
        if not item:
            raise SchemaValidationError("parse_error", f"empty definition in table {name!r}")
        if item[0].is_word(*_TABLE_CONSTRAINT_KEYWORDS):
            constraints.append(_parse_table_constraint(_Cursor(item), name))
        else:
            column, inline = _parse_column(_Cursor(item), name)
            columns.append(column)
            constraints.extend(inline)

    named = _name_constraints(name, constraints)
    pk = next((c for c in named if c.kind == PRIMARY_KEY), None)
    if pk is not None:
        columns = [replace(c, nullable=False) if c.name in pk.columns else c for c in columns]
    return Table(name=name, columns=tuple(columns), constraints=tuple(sorted(named, key=lambda c: c.name)))


def _parse_column(cursor: _Cursor, table: str) -> tuple[Column, list[Constraint]]:
    name = cursor.identifier()
    type_tokens = cursor.take_until(_COLUMN_KEYWORDS)
    if not type_tokens:
        raise SchemaValidationError("parse_error", f"column {table}.{name} has no type")
    data_type = normalize_type(" ".join(token.text for token in type_tokens))
    nullable = True
    default: str | None = None
    constraints: list[Constraint] = []
    constraint_name = ""
    while not cursor.at_end():
        if cursor.accept_word("CONSTRAINT"):
            constraint_name = cursor.identifier()
            continue
        if cursor.accept_word("NOT"):
            cursor.expect_word("NULL")
            nullable = False
        elif cursor.accept_word("NULL"):
            nullable = True
        elif cursor.accept_word("DEFAULT"):
            expression = cursor.take_until(_COLUMN_KEYWORDS)
            if not expression:
                raise SchemaValidationError("parse_error", f"column {table}.{name} has an empty DEFAULT")
            default = _render(expression)
        elif cursor.accept_word("PRIMARY"):
            cursor.expect_word("KEY")
            constraints.append(Constraint(constraint_name, PRIMARY_KEY, (name,)))
        elif cursor.accept_word("UNIQUE"):
            constraints.append(Constraint(constraint_name, UNIQUE, (name,)))
        elif cursor.accept_word("REFERENCES"):
            constraints.append(_parse_references(cursor, constraint_name, (name,)))
        elif cursor.accept_word("CHECK"):
            constraints.append(Constraint(constraint_name, CHECK, expression=_render(cursor.parenthesized())))
        else:
            raise SchemaValidationError("parse_error", f"unexpected token {cursor.take().text!r} in {table}.{name}")
        constraint_name = ""
    if constraint_name:
        raise SchemaValidationError("parse_error", f"constraint {constraint_name!r} in {table}.{name} has no body")
    return Column(name=name, data_type=data_type, nullable=nullable, default=default), constraints


def _parse_table_constraint(cursor: _Cursor, table: str) -> Constraint:
    name = cursor.identifier() if cursor.accept_word("CONSTRAINT") else ""
    if cursor.accept_word("PRIMARY"):
        cursor.expect_word("KEY")
        constraint = Constraint(name, PRIMARY_KEY, cursor.identifier_list())
    elif cursor.accept_word("UNIQUE"):
        constraint = Constraint(name, UNIQUE, cursor.identifier_list())
    elif cursor.accept_word("FOREIGN"):
        cursor.expect_word("KEY")
        columns = cursor.identifier_list()
        cursor.expect_word("REFERENCES")
        constraint = _parse_references(cursor, name, columns)
    elif cursor.accept_word("CHECK"):
        constraint = Constraint(name, CHECK, expression=_render(cursor.parenthesized()))
    else:
        raise SchemaValidationError("parse_error", f"unsupported constraint in table {table!r}")
    cursor.expect_end()
    return constraint


def _parse_references(cursor: _Cursor, name: str, columns: tuple[str, ...]) -> Constraint:
    ref_table = cursor.identifier()
    next_token = cursor.peek()
    ref_columns = cursor.identifier_list() if next_token is not None and next_token.is_punct("(") else ()
    actions: dict[str, str] = {}
    while cursor.accept_word("ON"):
        event = cursor.take()
        if not event.is_word("DELETE", "UPDATE") or event.text.upper() in actions:
            raise SchemaValidationError("parse_error", f"unexpected ON {event.text!r} in reference to {ref_table!r}")
        actions[event.text.upper()] = _parse_referential_action(cursor)
    return Constraint(
        name,
        FOREIGN_KEY,
        columns,
        ref_table=ref_table,
        ref_columns=ref_columns,
        on_delete=actions.get("DELETE"),
        on_update=actions.get("UPDATE"),
    )


def _parse_referential_action(cursor: _Cursor) -> str:
    for words in _REFERENTIAL_ACTIONS:
        if cursor.accept_word(words[0]):
            for word in words[1:]:
                cursor.expect_word(word)
            return " ".join(words)
    raise SchemaValidationError("parse_error", "expected a referential action")


def _name_constraints(table: str, constraints: list[Constraint]) -> list[Constraint]:
    named: list[Constraint] = []
    checks = 0
    for constraint in constraints:
        if constraint.kind == CHECK:
            checks += 1
        if constraint.name:
            named.append(constraint)
            continue
        columns = "_".join(constraint.columns)
        derived = {
            PRIMARY_KEY: f"{table}_pkey",
            UNIQUE: f"{table}_{columns}_key",
            FOREIGN_KEY: f"{table}_{columns}_fkey",
            CHECK: f"{table}_check{checks}",
        }[constraint.kind]
        named.append(replace(constraint, name=derived))
    return named


def _resolve_implicit_references(tables: list[Table]) -> list[Table]:
    """Point ``REFERENCES t`` clauses without a column list at the primary key of ``t``."""
    primary_keys = {table.name: table.primary_key for table in tables}
    resolved: list[Table] = []
    for table in tables:
        constraints = []
        for constraint in table.constraints:
            target_pk = primary_keys.get(constraint.ref_table or "")
            if constraint.kind == FOREIGN_KEY and not constraint.ref_columns and target_pk is not None:
                constraint = replace(constraint, ref_columns=target_pk.columns)
            constraints.append(constraint)
        resolved.append(Table(table.name, table.columns, tuple(constraints)))
    return resolved
