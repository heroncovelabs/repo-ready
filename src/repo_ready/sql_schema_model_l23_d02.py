"""Parse SQL DDL into a normalized, validated schema model.

Pure standard library.  :func:`parse_ddl` reads ``CREATE TABLE`` and
``CREATE [UNIQUE] INDEX`` statements and returns a :class:`Schema` of
:class:`Table`, :class:`Column`, :class:`Constraint` and :class:`Index`
values.  Anything else (other statements, schema-qualified names, partial
indexes, ``COLLATE`` and similar clauses) raises :class:`DdlParseError`
rather than being silently ignored.

Normalization makes equivalent DDL compare equal:

* unquoted identifiers are lower-cased; quoted ones keep their case;
* type names are upper-cased and aliases folded (``INT`` -> ``INTEGER``,
  ``DECIMAL`` -> ``NUMERIC``, ``CHARACTER VARYING`` -> ``VARCHAR``, ...);
* column-level ``PRIMARY KEY``, ``UNIQUE``, ``REFERENCES`` and ``CHECK``
  clauses become table constraints, and unnamed constraints get
  PostgreSQL-style names (``users_pkey``, ``users_email_key``,
  ``orders_user_id_fkey``, ``users_age_check``);
* primary-key columns are ``NOT NULL`` and a foreign key without referenced
  columns references the target table's primary key;
* tables, indexes and constraints are sorted by name; columns keep their
  declared order.

A :class:`Schema` validates itself on construction and raises
:class:`SchemaValidationError` for duplicate tables, columns, constraints or
indexes, references to unknown columns, and foreign keys whose target table
or columns do not exist or are not a primary key or unique key.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace
from typing import NamedTuple

__all__ = [
    "CONSTRAINT_KINDS",
    "VALIDATION_CODES",
    "Column",
    "Constraint",
    "DdlParseError",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "normalize_type",
    "parse_ddl",
    "quote_identifier",
]

#: Kinds of table constraint.
CONSTRAINT_KINDS = ("primary_key", "unique", "check", "foreign_key")

#: Values of :attr:`SchemaValidationError.code`.
VALIDATION_CODES = (
    "duplicate_table",
    "duplicate_column",
    "duplicate_constraint",
    "duplicate_primary_key",
    "duplicate_index",
    "unknown_column",
    "invalid_index_target",
    "invalid_foreign_key",
)

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "DECIMAL": "NUMERIC",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "TIMESTAMPTZ": "TIMESTAMP WITH TIME ZONE",
}

# Words that end a column's type and start one of its clauses.  Clauses this
# parser does not support are listed so they fail instead of joining the type.
_COLUMN_CLAUSE_KEYWORDS = frozenset(
    {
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
        "IDENTITY",
        "AUTO_INCREMENT",
        "AUTOINCREMENT",
    }
)
_TABLE_CONSTRAINT_KEYWORDS = ("CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK")
_NAME_SUFFIXES = {"primary_key": "pkey", "unique": "key", "check": "check", "foreign_key": "fkey"}

_SIMPLE_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]*")
_TOKEN_RE = re.compile(
    r"""
      (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    | (?P<qident>"(?:[^"]|"")*"|`[^`]*`)
    | (?P<string>'(?:[^']|'')*')
    | (?P<number>\d+(?:\.\d+)?)
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<punct>[(),;.])
    | (?P<op>[-+*/%<>=!|:&^~]+)
    """,
    re.VERBOSE | re.DOTALL,
)


class DdlParseError(ValueError):
    """Raised when DDL text is malformed or uses an unsupported construct."""


class SchemaValidationError(ValueError):
    """Raised when a schema is structurally invalid.

    ``code`` is one of :data:`VALIDATION_CODES`; ``subject`` names the
    offending object, such as ``"users"`` or ``"users.email"``.
    """

    def __init__(self, code: str, subject: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.subject = subject


def quote_identifier(name: str) -> str:
    """Return ``name`` as SQL, double-quoted unless it is a plain identifier."""
    if _SIMPLE_IDENTIFIER.fullmatch(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def normalize_type(data_type: str) -> str:
    """Return the canonical spelling of an upper-case SQL type name."""
    base, paren, rest = data_type.partition("(")
    base = " ".join(base.split())
    return _TYPE_ALIASES.get(base, base) + paren + rest


def _column_list(names: tuple[str, ...]) -> str:
    return "(" + ", ".join(quote_identifier(name) for name in names) + ")"


@dataclass(frozen=True)
class Column:
    """A table column; ``default`` is the normalized SQL expression or ``None``."""

    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None

    def to_sql(self) -> str:
        sql = f"{quote_identifier(self.name)} {self.data_type}"
        if not self.nullable:
            sql += " NOT NULL"
        if self.default is not None:
            sql += f" DEFAULT {self.default}"
        return sql


@dataclass(frozen=True)
class Constraint:
    """A table constraint of one of the :data:`CONSTRAINT_KINDS`.

    ``ref_table``, ``ref_columns``, ``on_delete`` and ``on_update`` apply to
    foreign keys, ``expression`` to checks.  ``NO ACTION`` is stored as
    ``None`` because it is the default.
    """

    kind: str
    name: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in CONSTRAINT_KINDS:
            raise ValueError(f"unknown constraint kind {self.kind!r}")

    def to_sql(self) -> str:
        head = f"CONSTRAINT {quote_identifier(self.name)}"
        if self.kind == "primary_key":
            return f"{head} PRIMARY KEY {_column_list(self.columns)}"
        if self.kind == "unique":
            return f"{head} UNIQUE {_column_list(self.columns)}"
        if self.kind == "check":
            return f"{head} CHECK ({self.expression})"
        sql = (
            f"{head} FOREIGN KEY {_column_list(self.columns)} "
            f"REFERENCES {quote_identifier(self.ref_table or '')} {_column_list(self.ref_columns)}"
        )
        if self.on_delete:
            sql += f" ON DELETE {self.on_delete}"
        if self.on_update:
            sql += f" ON UPDATE {self.on_update}"
        return sql


@dataclass(frozen=True)
class Table:
    """A table: columns in declared order, constraints sorted by name."""

    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def __post_init__(self) -> None:
        column_names: set[str] = set()
        for column in self.columns:
            if column.name in column_names:
                raise SchemaValidationError(
                    "duplicate_column",
                    f"{self.name}.{column.name}",
                    f"column {column.name!r} is declared more than once in table {self.name!r}",
                )
            column_names.add(column.name)
        constraint_names: set[str] = set()
        primary_key: Constraint | None = None
        for constraint in self.constraints:
            if constraint.name in constraint_names:
                raise SchemaValidationError(
                    "duplicate_constraint",
                    f"{self.name}.{constraint.name}",
                    f"constraint {constraint.name!r} is declared more than once in table {self.name!r}",
                )
            constraint_names.add(constraint.name)
            if constraint.kind == "primary_key":
                if primary_key is not None:
                    raise SchemaValidationError(
                        "duplicate_primary_key", self.name, f"table {self.name!r} has more than one primary key"
                    )
                primary_key = constraint
            for column_name in constraint.columns:
                if column_name not in column_names:
                    raise SchemaValidationError(
                        "unknown_column",
                        f"{self.name}.{column_name}",
                        f"constraint {constraint.name!r} uses unknown column {column_name!r} of table {self.name!r}",
                    )
        columns = tuple(self.columns)
        if primary_key is not None:
            columns = tuple(
                replace(column, nullable=False) if column.name in primary_key.columns else column
                for column in columns
            )
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "constraints", tuple(sorted(self.constraints, key=lambda c: c.name)))

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    @property
    def primary_key(self) -> Constraint | None:
        return next((c for c in self.constraints if c.kind == "primary_key"), None)

    def to_sql(self) -> str:
        items = [column.to_sql() for column in self.columns]
        items += [constraint.to_sql() for constraint in self.constraints]
        return f"CREATE TABLE {quote_identifier(self.name)} ({', '.join(items)})"


@dataclass(frozen=True)
class Index:
    """A named index on columns of one table."""

    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False

    def to_sql(self) -> str:
        statement = "CREATE UNIQUE INDEX" if self.unique else "CREATE INDEX"
        return f"{statement} {quote_identifier(self.name)} ON {quote_identifier(self.table)} {_column_list(self.columns)}"


@dataclass(frozen=True)
class Schema:
    """A validated set of tables and indexes, each sorted by name."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()
    _tables_by_name: dict[str, Table] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        tables_by_name: dict[str, Table] = {}
        for table in self.tables:
            if table.name in tables_by_name:
                raise SchemaValidationError(
                    "duplicate_table", table.name, f"table {table.name!r} is declared more than once"
                )
            tables_by_name[table.name] = table
        index_names: set[str] = set()
        for index in self.indexes:
            if index.name in index_names:
                raise SchemaValidationError(
                    "duplicate_index", index.name, f"index {index.name!r} is declared more than once"
                )
            index_names.add(index.name)
            _check_index_target(index, tables_by_name)
        for table in self.tables:
            for constraint in table.constraints:
                if constraint.kind == "foreign_key":
                    _check_foreign_key(table, constraint, tables_by_name, self.indexes)
        object.__setattr__(self, "tables", tuple(sorted(self.tables, key=lambda t: t.name)))
        object.__setattr__(self, "indexes", tuple(sorted(self.indexes, key=lambda i: i.name)))
        object.__setattr__(self, "_tables_by_name", tables_by_name)

    def table(self, name: str) -> Table | None:
        return self._tables_by_name.get(name)

    def to_sql(self) -> str:
        statements = [table.to_sql() for table in self.tables] + [index.to_sql() for index in self.indexes]
        return "".join(f"{statement};\n" for statement in statements)

    def to_dict(self) -> dict:
        return {
            "tables": [asdict(table) for table in self.tables],
            "indexes": [asdict(index) for index in self.indexes],
        }


def _check_index_target(index: Index, tables_by_name: dict[str, Table]) -> None:
    table = tables_by_name.get(index.table)
    if table is None:
        raise SchemaValidationError(
            "invalid_index_target", index.name, f"index {index.name!r} is on unknown table {index.table!r}"
        )
    for column_name in index.columns:
        if table.column(column_name) is None:
            raise SchemaValidationError(
                "invalid_index_target",
                index.name,
                f"index {index.name!r} uses unknown column {column_name!r} of table {index.table!r}",
            )


def _check_foreign_key(
    table: Table, constraint: Constraint, tables_by_name: dict[str, Table], indexes: tuple[Index, ...]
) -> None:
    subject = f"{table.name}.{constraint.name}"

    def invalid(reason: str) -> SchemaValidationError:
        return SchemaValidationError("invalid_foreign_key", subject, f"foreign key {constraint.name!r} {reason}")

    target = tables_by_name.get(constraint.ref_table or "")
    if target is None:
        raise invalid(f"references unknown table {constraint.ref_table!r}")
    if not constraint.ref_columns:
        raise invalid(f"names no columns and table {target.name!r} has no primary key")
    if len(constraint.ref_columns) != len(constraint.columns):
        raise invalid(f"has {len(constraint.columns)} columns but references {len(constraint.ref_columns)}")
    for column_name in constraint.ref_columns:
        if target.column(column_name) is None:
            raise invalid(f"references unknown column {column_name!r} of table {target.name!r}")
    unique_keys = [set(c.columns) for c in target.constraints if c.kind in ("primary_key", "unique")]
    unique_keys += [set(i.columns) for i in indexes if i.unique and i.table == target.name]
    if set(constraint.ref_columns) not in unique_keys:
        raise invalid(f"references columns of table {target.name!r} that are not a primary key or unique key")


class _Token(NamedTuple):
    kind: str
    value: str
    position: int

    def is_word(self, *words: str) -> bool:
        return self.kind == "word" and self.value.upper() in words

    def is_punct(self, char: str) -> bool:
        return self.kind == "punct" and self.value == char


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None or (text.startswith("/*", position) and match.lastgroup != "space"):
            raise DdlParseError(f"unexpected or unterminated input {text[position]!r} at offset {position}")
        if match.lastgroup != "space":
            tokens.append(_Token(match.lastgroup or "", match.group(), position))
        position = match.end()
    return tokens


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = [[]]
    for token in tokens:
        if token.is_punct(";"):
            statements.append([])
        else:
            statements[-1].append(token)
    return [statement for statement in statements if statement]


def _split_commas(tokens: list[_Token]) -> list[list[_Token]]:
    items: list[list[_Token]] = [[]]
    depth = 0
    for token in tokens:
        if token.is_punct(",") and depth == 0:
            items.append([])
            continue
        if token.is_punct("("):
            depth += 1
        elif token.is_punct(")"):
            depth -= 1
        items[-1].append(token)
    for item in items:
        if not item:
            raise DdlParseError("empty item in comma-separated list")
    return items


def _render(tokens: list[_Token]) -> str:
    """Render an expression with upper-case keywords and canonical spacing."""
    text = ""
    previous: _Token | None = None
    for token in tokens:
        glued = previous is None or (
            token.is_punct(")")
            or token.is_punct(",")
            or token.is_punct(".")
            or previous.is_punct("(")
            or previous.is_punct(".")
            or (token.is_punct("(") and previous.kind in ("word", "qident"))
        )
        text += ("" if glued else " ") + (token.value.upper() if token.kind == "word" else token.value)
        previous = token
    return text


class _Cursor:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.index = 0

    def error(self, message: str) -> DdlParseError:
        token = self.peek() or self.tokens[-1]
        return DdlParseError(f"{message} at offset {token.position}")

    def peek(self) -> _Token | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def at_end(self) -> bool:
        return self.index >= len(self.tokens)

    def next(self) -> _Token:
        token = self.peek()
        if token is None:
            raise self.error("unexpected end of statement")
        self.index += 1
        return token

    def accept(self, *words: str) -> bool:
        window = self.tokens[self.index : self.index + len(words)]
        if len(window) == len(words) and all(token.is_word(word) for token, word in zip(window, words)):
            self.index += len(words)
            return True
        return False

    def expect(self, *words: str) -> None:
        if not self.accept(*words):
            raise self.error(f"expected {' '.join(words)}")

    def identifier(self) -> str:
        token = self.next()
        if token.kind == "word":
            name = token.value.lower()
        elif token.kind == "qident":
            name = token.value[1:-1].replace('""', '"')
        else:
            raise DdlParseError(f"expected an identifier, got {token.value!r} at offset {token.position}")
        if (following := self.peek()) is not None and following.is_punct("."):
            raise self.error("schema-qualified names are not supported")
        return name

    def group(self) -> list[_Token]:
        """Consume a parenthesized group and return the tokens inside it."""
        if not (opening := self.next()).is_punct("("):
            raise DdlParseError(f"expected '(', got {opening.value!r} at offset {opening.position}")
        start, depth = self.index, 1
        while depth:
            token = self.next()
            depth += token.is_punct("(") - token.is_punct(")")
        return self.tokens[start : self.index - 1]

    def finish(self) -> None:
        if not self.at_end():
            raise self.error(f"unsupported clause {self.tokens[self.index].value!r}")


def _identifier_list(tokens: list[_Token]) -> tuple[str, ...]:
    names = []
    for item in _split_commas(tokens):
        cursor = _Cursor(item)
        names.append(cursor.identifier())
        cursor.finish()
    return tuple(names)


def _data_type(cursor: _Cursor) -> str:
    parts: list[str] = []
    while (token := cursor.peek()) is not None:
        if token.kind == "word" and token.value.upper() not in _COLUMN_CLAUSE_KEYWORDS:
            parts.append(cursor.next().value.upper())
        elif token.is_punct("(") and parts and not parts[-1].endswith(")"):
            parts[-1] += "(" + ",".join(_render(item) for item in _split_commas(cursor.group())) + ")"
        else:
            break
    if not parts:
        raise cursor.error("expected a column type")
    return normalize_type(" ".join(parts))


def _default_expression(cursor: _Cursor) -> str:
    token = cursor.peek()
    if token is not None and token.is_punct("("):
        return "(" + _render(cursor.group()) + ")"
    token = cursor.next()
    following = cursor.peek()
    if token.kind == "op" and token.value in ("-", "+") and following is not None and following.kind == "number":
        return token.value + cursor.next().value
    if token.kind == "word" and following is not None and following.is_punct("("):
        return token.value.upper() + "(" + _render(cursor.group()) + ")"
    return _render([token])


def _foreign_key_action(cursor: _Cursor) -> str | None:
    for words in (("CASCADE",), ("RESTRICT",), ("SET", "NULL"), ("SET", "DEFAULT")):
        if cursor.accept(*words):
            return " ".join(words)
    cursor.expect("NO", "ACTION")
    return None


def _reference(cursor: _Cursor, name: str, columns: tuple[str, ...]) -> Constraint:
    ref_table = cursor.identifier()
    token = cursor.peek()
    ref_columns = _identifier_list(cursor.group()) if token is not None and token.is_punct("(") else ()
    actions: dict[str, str | None] = {}
    while cursor.accept("ON"):
        if cursor.accept("DELETE"):
            actions["on_delete"] = _foreign_key_action(cursor)
        else:
            cursor.expect("UPDATE")
            actions["on_update"] = _foreign_key_action(cursor)
    return Constraint("foreign_key", name, columns, ref_table=ref_table, ref_columns=ref_columns, **actions)


# A constraint as parsed, before naming, paired with the columns its
# generated name mentions.
_Pending = tuple[Constraint, tuple[str, ...]]


def _column_definition(cursor: _Cursor) -> tuple[Column, list[_Pending]]:
    name = cursor.identifier()
    data_type = _data_type(cursor)
    nullable, default = True, None
    pending: list[_Pending] = []
    while not cursor.at_end():
        constraint_name = cursor.identifier() if cursor.accept("CONSTRAINT") else ""
        if cursor.accept("NOT", "NULL"):
            nullable = False
        elif cursor.accept("NULL"):
            nullable = True
        elif cursor.accept("DEFAULT"):
            default = _default_expression(cursor)
        elif cursor.accept("PRIMARY", "KEY"):
            pending.append((Constraint("primary_key", constraint_name, (name,)), ()))
        elif cursor.accept("UNIQUE"):
            pending.append((Constraint("unique", constraint_name, (name,)), (name,)))
        elif cursor.accept("REFERENCES"):
            pending.append((_reference(cursor, constraint_name, (name,)), (name,)))
        elif cursor.accept("CHECK"):
            pending.append((Constraint("check", constraint_name, expression=_render(cursor.group())), (name,)))
        else:
            raise cursor.error(f"unsupported clause {cursor.next().value!r} in column {name!r}")
    return Column(name, data_type, nullable, default), pending


def _table_constraint(cursor: _Cursor) -> _Pending:
    name = cursor.identifier() if cursor.accept("CONSTRAINT") else ""
    if cursor.accept("PRIMARY", "KEY"):
        result: _Pending = (Constraint("primary_key", name, _identifier_list(cursor.group())), ())
    elif cursor.accept("UNIQUE"):
        columns = _identifier_list(cursor.group())
        result = (Constraint("unique", name, columns), columns)
    elif cursor.accept("FOREIGN", "KEY"):
        columns = _identifier_list(cursor.group())
        cursor.expect("REFERENCES")
        result = (_reference(cursor, name, columns), columns)
    elif cursor.accept("CHECK"):
        result = (Constraint("check", name, expression=_render(cursor.group())), ())
    else:
        raise cursor.error("expected PRIMARY KEY, UNIQUE, FOREIGN KEY or CHECK")
    cursor.finish()
    return result


def _name_constraints(table_name: str, pending: list[_Pending]) -> tuple[Constraint, ...]:
    used = {constraint.name for constraint, _ in pending if constraint.name}
    named = []
    for constraint, name_columns in pending:
        if not constraint.name:
            stem = "_".join((table_name, *name_columns, _NAME_SUFFIXES[constraint.kind]))
            name, counter = stem, 1
            while name in used:
                name, counter = f"{stem}{counter}", counter + 1
            used.add(name)
            constraint = replace(constraint, name=name)
        named.append(constraint)
    return tuple(named)


def _parse_create_table(cursor: _Cursor) -> Table:
    cursor.accept("IF", "NOT", "EXISTS")
    name = cursor.identifier()
    body = cursor.group()
    cursor.finish()
    if not body:
        raise cursor.error(f"table {name!r} has no columns")
    columns: list[Column] = []
    pending: list[_Pending] = []
    for item in _split_commas(body):
        item_cursor = _Cursor(item)
        if item[0].is_word(*_TABLE_CONSTRAINT_KEYWORDS):
            pending.append(_table_constraint(item_cursor))
        else:
            column, column_constraints = _column_definition(item_cursor)
            columns.append(column)
            pending.extend(column_constraints)
    return Table(name, tuple(columns), _name_constraints(name, pending))


def _parse_create_index(cursor: _Cursor, unique: bool) -> Index:
    cursor.accept("IF", "NOT", "EXISTS")
    name = cursor.identifier()
    cursor.expect("ON")
    table = cursor.identifier()
    columns = _identifier_list(cursor.group())
    cursor.finish()
    return Index(name, table, columns, unique)


def _resolve_foreign_keys(tables: list[Table]) -> list[Table]:
    """Point foreign keys without referenced columns at the target's primary key."""
    primary_keys = {table.name: table.primary_key.columns for table in tables if table.primary_key}
    return [
        replace(
            table,
            constraints=tuple(
                replace(c, ref_columns=primary_keys.get(c.ref_table or "", ()))
                if c.kind == "foreign_key" and not c.ref_columns
                else c
                for c in table.constraints
            ),
        )
        for table in tables
    ]


def parse_ddl(text: str) -> Schema:
    """Parse ``CREATE TABLE`` / ``CREATE INDEX`` DDL into a validated :class:`Schema`.

    Raises :class:`DdlParseError` for malformed or unsupported DDL and
    :class:`SchemaValidationError` for an invalid schema.
    """
    tables: list[Table] = []
    indexes: list[Index] = []
    for statement in _split_statements(_tokenize(text)):
        cursor = _Cursor(statement)
        if not cursor.accept("CREATE"):
            raise cursor.error(f"unsupported statement starting with {statement[0].value!r}")
        if cursor.accept("TABLE"):
            tables.append(_parse_create_table(cursor))
        elif cursor.accept("UNIQUE", "INDEX"):
            indexes.append(_parse_create_index(cursor, unique=True))
        elif cursor.accept("INDEX"):
            indexes.append(_parse_create_index(cursor, unique=False))
        else:
            raise cursor.error("only CREATE TABLE and CREATE INDEX statements are supported")
    return Schema(tuple(_resolve_foreign_keys(tables)), tuple(indexes))
