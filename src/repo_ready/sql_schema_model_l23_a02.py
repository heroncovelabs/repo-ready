"""Structured DDL parser and normalized SQL schema model.

Pure standard library.  :func:`parse_schema` reads a subset of SQL DDL --
``CREATE TABLE`` and ``CREATE [UNIQUE] INDEX`` statements -- into an
immutable, normalized :class:`Schema`:

- unquoted identifiers are lower-cased; quoted ones (``"x"``, ```x```,
  ``[x]``) keep their exact spelling;
- type names are upper-cased and common aliases collapsed (``INT`` ->
  ``INTEGER``, ``CHARACTER VARYING(20)`` -> ``VARCHAR(20)``, ...);
- column-level ``PRIMARY KEY`` / ``UNIQUE`` / ``REFERENCES`` / ``CHECK``
  clauses become table-level :class:`Constraint` objects, so inline and
  out-of-line spellings compare equal; primary-key columns are ``NOT NULL``
  and a ``REFERENCES`` clause without columns targets the primary key;
- tables and indexes are sorted by name and constraints by definition, while
  columns keep their declared order.

Every :class:`Schema` validates itself on construction and fails closed with
a :class:`SchemaValidationError` whose ``code`` names the violated rule:
``duplicate_table``, ``duplicate_column``, ``duplicate_index``,
``duplicate_constraint``, ``empty_table``, ``multiple_primary_keys``,
``unknown_table``, ``unknown_column`` or ``invalid_foreign_key`` (missing
target table or columns, column-count mismatch, or target columns not covered
by a primary key, unique constraint or unique index).  Malformed or
unsupported DDL raises :class:`SchemaParseError`.

Supported index definitions list plain column names only; expression,
partial and schema-qualified definitions are rejected rather than guessed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"


class SchemaError(ValueError):
    """Base class for every error raised while reading or validating a schema."""


class SchemaParseError(SchemaError):
    """The DDL text is malformed or uses an unsupported construct."""


class SchemaValidationError(SchemaError):
    """The schema is structurally invalid; ``code`` names the violated rule."""

    def __init__(self, code: str, subject: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.subject = subject
        self.message = message


_SIMPLE_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]*\Z")
_RESERVED_WORDS = frozenset(
    {
        "all", "and", "as", "check", "column", "constraint", "create",
        "default", "foreign", "from", "group", "index", "key", "not", "null",
        "on", "or", "order", "primary", "references", "select", "table", "to",
        "unique", "user", "where",
    }
)


def quote_identifier(name: str) -> str:
    """Render ``name`` bare when that is unambiguous, double-quoted otherwise."""
    if _SIMPLE_IDENTIFIER.match(name) and name not in _RESERVED_WORDS:
        return name
    return '"' + name.replace('"', '""') + '"'


def _column_list(columns: Iterable[str]) -> str:
    return "(" + ", ".join(quote_identifier(column) for column in columns) + ")"


_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "DECIMAL": "NUMERIC",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
    "TIMESTAMP WITHOUT TIME ZONE": "TIMESTAMP",
    "TIMESTAMP WITH TIME ZONE": "TIMESTAMPTZ",
}
_TYPE_SHAPE = re.compile(
    r"(?P<base>[A-Z0-9_ ]+?)(?:\s*(?P<args>\([^)]*\))\s*(?P<rest>[A-Z0-9_ ]*))?\Z"
)


def normalize_type(data_type: str) -> str:
    """Upper-case ``data_type``, collapse whitespace and resolve aliases."""
    text = " ".join(data_type.upper().split())
    match = _TYPE_SHAPE.match(text)
    if match is None:
        return text
    words = (match["base"].strip(), (match["rest"] or "").strip())
    key = " ".join(word for word in words if word)
    args = (match["args"] or "").replace(" ", "")
    return _TYPE_ALIASES.get(key, key) + args


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_type", normalize_type(self.data_type))

    def to_sql(self) -> str:
        parts = [quote_identifier(self.name), self.data_type]
        if not self.nullable:
            parts.append("NOT NULL")
        if self.default is not None:
            parts.append(f"DEFAULT {self.default}")
        return " ".join(parts)


@dataclass(frozen=True)
class Constraint:
    kind: str
    columns: tuple[str, ...] = ()
    name: str | None = None
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None

    @property
    def definition(self) -> tuple[str, ...]:
        """Name-independent identity used to sort and diff constraints."""
        return (
            self.kind,
            ",".join(self.columns),
            self.ref_table or "",
            ",".join(self.ref_columns),
            self.on_delete or "",
            self.on_update or "",
            self.expression or "",
        )

    def resolved_name(self, table: str) -> str:
        """The explicit name, or the PostgreSQL default name for ``table``."""
        if self.name:
            return self.name
        if self.kind == PRIMARY_KEY:
            return f"{table}_pkey"
        if self.kind == CHECK:
            return f"{table}_check"
        suffix = "key" if self.kind == UNIQUE else "fkey"
        return "_".join((table, *self.columns, suffix))

    def body_sql(self) -> str:
        if self.kind == PRIMARY_KEY:
            return f"PRIMARY KEY {_column_list(self.columns)}"
        if self.kind == UNIQUE:
            return f"UNIQUE {_column_list(self.columns)}"
        if self.kind == CHECK:
            return f"CHECK ({self.expression})"
        sql = (
            f"FOREIGN KEY {_column_list(self.columns)} REFERENCES "
            f"{quote_identifier(self.ref_table or '')} {_column_list(self.ref_columns)}"
        )
        if self.on_delete:
            sql += f" ON DELETE {self.on_delete}"
        if self.on_update:
            sql += f" ON UPDATE {self.on_update}"
        return sql

    def to_sql(self) -> str:
        prefix = f"CONSTRAINT {quote_identifier(self.name)} " if self.name else ""
        return prefix + self.body_sql()


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False

    def to_sql(self) -> str:
        unique = "UNIQUE " if self.unique else ""
        return (
            f"CREATE {unique}INDEX {quote_identifier(self.name)} ON "
            f"{quote_identifier(self.table)} {_column_list(self.columns)};"
        )


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", tuple(self.columns))
        ordered = sorted(self.constraints, key=lambda c: (c.definition, c.name or ""))
        object.__setattr__(self, "constraints", tuple(ordered))

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    @property
    def primary_key(self) -> Constraint | None:
        return next((c for c in self.constraints if c.kind == PRIMARY_KEY), None)

    def to_sql(self) -> str:
        items = [column.to_sql() for column in self.columns]
        items += [constraint.to_sql() for constraint in self.constraints]
        return f"CREATE TABLE {quote_identifier(self.name)} ({', '.join(items)});"


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def __post_init__(self) -> None:
        validate_schema(self.tables, self.indexes)
        object.__setattr__(self, "tables", tuple(sorted(self.tables, key=lambda t: t.name)))
        object.__setattr__(self, "indexes", tuple(sorted(self.indexes, key=lambda i: i.name)))

    @property
    def table_names(self) -> tuple[str, ...]:
        return tuple(table.name for table in self.tables)

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)

    def index(self, name: str) -> Index | None:
        return next((index for index in self.indexes if index.name == name), None)


def validate_schema(tables: Sequence[Table], indexes: Sequence[Index]) -> None:
    """Raise :class:`SchemaValidationError` on the first structural problem."""
    by_name: dict[str, Table] = {}
    for table in tables:
        if table.name in by_name:
            raise SchemaValidationError(
                "duplicate_table", table.name, f"table {table.name!r} is defined more than once"
            )
        by_name[table.name] = table
    for table in tables:
        _validate_table(table)
    index_names: set[str] = set()
    for index in indexes:
        if index.name in index_names:
            raise SchemaValidationError(
                "duplicate_index", index.name, f"index {index.name!r} is defined more than once"
            )
        index_names.add(index.name)
        table = by_name.get(index.table)
        if table is None:
            raise SchemaValidationError(
                "unknown_table", index.name,
                f"index {index.name!r} is on unknown table {index.table!r}",
            )
        _check_columns(table, index.columns, f"index {index.name!r}")
    for table in tables:
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                _validate_foreign_key(table, constraint, by_name, indexes)


def _validate_table(table: Table) -> None:
    if not table.columns:
        raise SchemaValidationError("empty_table", table.name, f"table {table.name!r} has no columns")
    seen: set[str] = set()
    for name in table.column_names:
        if name in seen:
            raise SchemaValidationError(
                "duplicate_column", f"{table.name}.{name}",
                f"column {name!r} is defined more than once in table {table.name!r}",
            )
        seen.add(name)
    if sum(1 for c in table.constraints if c.kind == PRIMARY_KEY) > 1:
        raise SchemaValidationError(
            "multiple_primary_keys", table.name, f"table {table.name!r} has more than one primary key"
        )
    constraint_names: set[str] = set()
    for constraint in table.constraints:
        name = constraint.resolved_name(table.name)
        if constraint.name and name in constraint_names:
            raise SchemaValidationError(
                "duplicate_constraint", f"{table.name}.{name}",
                f"constraint {name!r} is defined more than once in table {table.name!r}",
            )
        constraint_names.add(name)
        _check_columns(table, constraint.columns, f"constraint {name!r}")


def _check_columns(table: Table, columns: Sequence[str], owner: str) -> None:
    for column in columns:
        if table.column(column) is None:
            raise SchemaValidationError(
                "unknown_column", f"{table.name}.{column}",
                f"{owner} uses unknown column {column!r} of table {table.name!r}",
            )


def _validate_foreign_key(
    table: Table,
    constraint: Constraint,
    tables: dict[str, Table],
    indexes: Sequence[Index],
) -> None:
    subject = f"{table.name}.{constraint.resolved_name(table.name)}"

    def fail(reason: str) -> SchemaValidationError:
        return SchemaValidationError("invalid_foreign_key", subject, f"foreign key {subject!r} {reason}")

    target = tables.get(constraint.ref_table or "")
    if target is None:
        raise fail(f"references unknown table {constraint.ref_table!r}")
    if not constraint.ref_columns:
        raise fail(f"names no columns and table {target.name!r} has no primary key")
    if len(constraint.ref_columns) != len(constraint.columns):
        raise fail("has a different number of local and referenced columns")
    for column in constraint.ref_columns:
        if target.column(column) is None:
            raise fail(f"references unknown column {column!r} of table {target.name!r}")
    keys = {frozenset(c.columns) for c in target.constraints if c.kind in (PRIMARY_KEY, UNIQUE)}
    keys |= {frozenset(i.columns) for i in indexes if i.unique and i.table == target.name}
    if frozenset(constraint.ref_columns) not in keys:
        raise fail(f"targets columns of {target.name!r} not covered by a primary key or unique key")


# --------------------------------------------------------------------------
# Parsing


class _Token(NamedTuple):
    kind: str
    value: str
    pos: int

    @property
    def keyword(self) -> str:
        return self.value.upper() if self.kind == "word" else ""


_TOKEN_RE = re.compile(
    r"""
      (?P<ws>\s+)
    | (?P<comment>--[^\n]*|/\*.*?\*/)
    | (?P<string>'(?:[^']|'')*')
    | (?P<qident>"(?:[^"]|"")+"|`[^`]+`|\[[^\]]+\])
    | (?P<number>\d+(?:\.\d+)?)
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<punct>[(),;])
    | (?P<op>::|<>|<=|>=|!=|\|\||[-+*/%=<>])
    """,
    re.VERBOSE | re.DOTALL,
)
_COLUMN_CLAUSE_START = frozenset(
    {"CONSTRAINT", "NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK"}
)
# Words that may follow the first word of a multi-word type name.
_TYPE_CONTINUATION = frozenset({"VARYING", "PRECISION", "WITH", "WITHOUT", "TIME", "ZONE"})
_TABLE_CONSTRAINT_START = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"})
_SPACED_BEFORE_PAREN = frozenset({"AND", "OR", "NOT", "IN", "IS", "AS", "EXISTS", "BETWEEN"})
_FK_ACTIONS = (("CASCADE",), ("RESTRICT",), ("NO", "ACTION"), ("SET", "NULL"), ("SET", "DEFAULT"))


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            raise SchemaParseError(f"unexpected or unterminated input at offset {pos}: {text[pos:pos + 20]!r}")
        kind = match.lastgroup or ""
        if kind not in ("ws", "comment"):
            tokens.append(_Token(kind, match.group(), pos))
        pos = match.end()
    return tokens


def _is_punct(token: _Token | None, value: str) -> bool:
    return token is not None and token.kind == "punct" and token.value == value


def _split(tokens: Sequence[_Token], separator: str) -> list[list[_Token]]:
    """Split ``tokens`` on ``separator`` outside parentheses."""
    parts: list[list[_Token]] = [[]]
    depth = 0
    for token in tokens:
        if _is_punct(token, "("):
            depth += 1
        elif _is_punct(token, ")"):
            depth -= 1
            if depth < 0:
                raise SchemaParseError(f"unbalanced ')' at offset {token.pos}")
        if depth == 0 and _is_punct(token, separator):
            parts.append([])
        else:
            parts[-1].append(token)
    if depth:
        raise SchemaParseError("unbalanced '(' in DDL")
    return parts


def _identifier_text(token: _Token) -> str:
    if token.kind == "word":
        return token.value.lower()
    if token.kind == "qident":
        inner = token.value[1:-1]
        return inner.replace('""', '"') if token.value[0] == '"' else inner
    raise SchemaParseError(f"expected an identifier at offset {token.pos}, found {token.value!r}")


def _token_text(token: _Token) -> str:
    if token.kind == "word":
        return token.value.lower()
    if token.kind == "qident":
        return quote_identifier(_identifier_text(token))
    return token.value


def _render(tokens: Sequence[_Token]) -> str:
    """Render an expression with canonical spacing and identifier case."""
    out = ""
    for i, token in enumerate(tokens):
        if i and not _glued(tokens[i - 2] if i > 1 else None, tokens[i - 1], token):
            out += " "
        out += _token_text(token)
    return out


def _glued(before: _Token | None, prev: _Token, token: _Token) -> bool:
    if _is_punct(prev, "(") or prev.value == "::" or token.value == "::":
        return True
    if _is_punct(token, ")") or _is_punct(token, ","):
        return True
    if _is_punct(token, "("):
        return prev.kind == "word" and prev.keyword not in _SPACED_BEFORE_PAREN
    # A sign at the start or after an operator or separator is unary.
    is_sign = prev.kind == "op" and prev.value in ("-", "+")
    return is_sign and (
        before is None or before.kind == "op" or _is_punct(before, "(") or _is_punct(before, ",")
    )


class _Cursor:
    def __init__(self, tokens: Sequence[_Token]) -> None:
        self.tokens = list(tokens)
        self.index = 0

    def peek(self) -> _Token | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def at_end(self) -> bool:
        return self.index >= len(self.tokens)

    def next(self) -> _Token:
        token = self.peek()
        if token is None:
            last = self.tokens[-1] if self.tokens else None
            where = f"after {last.value!r}" if last else "in empty statement"
            raise SchemaParseError(f"unexpected end of statement {where}")
        self.index += 1
        return token

    def accept(self, *keywords: str) -> bool:
        window = self.tokens[self.index:self.index + len(keywords)]
        if len(window) == len(keywords) and all(t.keyword == k for t, k in zip(window, keywords)):
            self.index += len(keywords)
            return True
        return False

    def expect(self, *keywords: str) -> None:
        if not self.accept(*keywords):
            found = self.peek()
            near = f"{found.value!r} at offset {found.pos}" if found else "end of statement"
            raise SchemaParseError(f"expected {' '.join(keywords)!r}, found {near}")

    def identifier(self) -> str:
        return _identifier_text(self.next())

    def parenthesized(self) -> list[_Token]:
        """Consume a balanced ``( ... )`` group and return it with its parens."""
        start = self.next()
        if not _is_punct(start, "("):
            raise SchemaParseError(f"expected '(' at offset {start.pos}, found {start.value!r}")
        depth = 1
        group = [start]
        while depth:
            token = self.next()
            if _is_punct(token, "("):
                depth += 1
            elif _is_punct(token, ")"):
                depth -= 1
            group.append(token)
        return group

    def group(self) -> list[_Token]:
        return self.parenthesized()[1:-1]

    def term(self) -> list[_Token]:
        if _is_punct(self.peek(), "("):
            return self.parenthesized()
        token = self.next()
        if token.kind not in ("word", "qident", "string", "number"):
            raise SchemaParseError(f"unexpected {token.value!r} at offset {token.pos}")
        if token.kind == "word" and _is_punct(self.peek(), "("):
            return [token, *self.parenthesized()]
        return [token]

    def ensure_end(self) -> None:
        token = self.peek()
        if token is not None:
            raise SchemaParseError(f"unexpected {token.value!r} at offset {token.pos}")


def parse_schema(ddl: str) -> Schema:
    """Parse ``CREATE TABLE`` / ``CREATE [UNIQUE] INDEX`` DDL into a :class:`Schema`."""
    tables: list[Table] = []
    indexes: list[Index] = []
    for statement in _split(_tokenize(ddl), ";"):
        if not statement:
            continue
        cursor = _Cursor(statement)
        cursor.expect("CREATE")
        if cursor.accept("TABLE"):
            tables.append(_parse_table(cursor))
        elif cursor.accept("UNIQUE", "INDEX"):
            indexes.append(_parse_index(cursor, unique=True))
        elif cursor.accept("INDEX"):
            indexes.append(_parse_index(cursor, unique=False))
        else:
            token = cursor.peek()
            found = repr(token.value) if token else "nothing"
            raise SchemaParseError(f"unsupported statement: CREATE {found}")
    return Schema(tuple(_resolve_foreign_keys(tables)), tuple(indexes))


def _resolve_foreign_keys(tables: list[Table]) -> list[Table]:
    """Point ``REFERENCES t`` clauses without columns at the primary key of ``t``."""
    primary_keys: dict[str, tuple[str, ...]] = {}
    for table in tables:
        if table.primary_key is not None:
            primary_keys.setdefault(table.name, table.primary_key.columns)
    resolved = []
    for table in tables:
        constraints = tuple(
            replace(c, ref_columns=primary_keys.get(c.ref_table or "", ()))
            if c.kind == FOREIGN_KEY and not c.ref_columns
            else c
            for c in table.constraints
        )
        resolved.append(replace(table, constraints=constraints))
    return resolved


def _parse_table(cursor: _Cursor) -> Table:
    cursor.accept("IF", "NOT", "EXISTS")
    name = cursor.identifier()
    body = cursor.group()
    cursor.ensure_end()
    columns: list[Column] = []
    constraints: list[Constraint] = []
    for item in _split(body, ","):
        if not item:
            raise SchemaParseError(f"empty definition in table {name!r}")
        item_cursor = _Cursor(item)
        if item[0].keyword in _TABLE_CONSTRAINT_START:
            constraints.append(_parse_table_constraint(item_cursor))
        else:
            column, inline = _parse_column(item_cursor)
            columns.append(column)
            constraints.extend(inline)
    key_columns = {col for c in constraints if c.kind == PRIMARY_KEY for col in c.columns}
    columns = [replace(c, nullable=False) if c.name in key_columns else c for c in columns]
    return Table(name, tuple(columns), tuple(constraints))


def _parse_column(cursor: _Cursor) -> tuple[Column, list[Constraint]]:
    name = cursor.identifier()
    token = cursor.peek()
    if token is None or token.kind != "word" or token.keyword in _COLUMN_CLAUSE_START:
        raise SchemaParseError(f"column {name!r} has no type")
    data_type = cursor.next().value
    while True:
        token = cursor.peek()
        if _is_punct(token, "("):
            args = _split(cursor.group(), ",")
            data_type += "(" + ",".join(_render(arg) for arg in args) + ")"
        elif token is not None and token.keyword in _TYPE_CONTINUATION:
            data_type += " " + cursor.next().value
        else:
            break

    nullable = True
    default = None
    constraints: list[Constraint] = []
    constraint_name = None
    while not cursor.at_end():
        if cursor.accept("CONSTRAINT"):
            constraint_name = cursor.identifier()
            continue
        if cursor.accept("NOT", "NULL"):
            nullable = False
        elif cursor.accept("NULL"):
            nullable = True
        elif cursor.accept("DEFAULT"):
            default = _parse_default(cursor)
        elif cursor.accept("PRIMARY", "KEY"):
            constraints.append(Constraint(PRIMARY_KEY, (name,), constraint_name))
        elif cursor.accept("UNIQUE"):
            constraints.append(Constraint(UNIQUE, (name,), constraint_name))
        elif cursor.accept("REFERENCES"):
            constraints.append(_parse_references(cursor, (name,), constraint_name))
        elif cursor.accept("CHECK"):
            constraints.append(Constraint(CHECK, name=constraint_name, expression=_render(cursor.group())))
        else:
            token = cursor.next()
            raise SchemaParseError(f"unsupported clause {token.value!r} in column {name!r}")
        constraint_name = None
    return Column(name, data_type, nullable, default), constraints


def _parse_default(cursor: _Cursor) -> str:
    tokens: list[_Token] = []
    token = cursor.peek()
    if token is not None and token.kind == "op" and token.value in ("-", "+"):
        tokens.append(cursor.next())
    tokens.extend(cursor.term())
    while (token := cursor.peek()) is not None and token.value == "::":
        tokens.append(cursor.next())
        tokens.extend(cursor.term())
    return _render(tokens)


def _parse_references(cursor: _Cursor, columns: tuple[str, ...], name: str | None) -> Constraint:
    ref_table = cursor.identifier()
    ref_columns: tuple[str, ...] = ()
    if _is_punct(cursor.peek(), "("):
        ref_columns = _identifier_list(cursor.group())
    actions: dict[str, str | None] = {"DELETE": None, "UPDATE": None}
    while cursor.accept("ON"):
        event = cursor.next().keyword
        if event not in actions:
            raise SchemaParseError(f"expected DELETE or UPDATE after ON in reference to {ref_table!r}")
        action = next((words for words in _FK_ACTIONS if cursor.accept(*words)), None)
        if action is None:
            raise SchemaParseError(f"unsupported ON {event} action in reference to {ref_table!r}")
        # NO ACTION is the default, so it is normalized away.
        actions[event] = None if action == ("NO", "ACTION") else " ".join(action)
    return Constraint(
        FOREIGN_KEY, columns, name, ref_table, ref_columns,
        on_delete=actions["DELETE"], on_update=actions["UPDATE"],
    )


def _identifier_list(tokens: Sequence[_Token]) -> tuple[str, ...]:
    names = []
    for part in _split(tokens, ","):
        if len(part) != 1:
            raise SchemaParseError(f"expected a plain column name, found {_render(part)!r}")
        names.append(_identifier_text(part[0]))
    return tuple(names)


def _parse_table_constraint(cursor: _Cursor) -> Constraint:
    name = cursor.identifier() if cursor.accept("CONSTRAINT") else None
    if cursor.accept("PRIMARY", "KEY"):
        constraint = Constraint(PRIMARY_KEY, _identifier_list(cursor.group()), name)
    elif cursor.accept("UNIQUE"):
        constraint = Constraint(UNIQUE, _identifier_list(cursor.group()), name)
    elif cursor.accept("FOREIGN", "KEY"):
        columns = _identifier_list(cursor.group())
        cursor.expect("REFERENCES")
        constraint = _parse_references(cursor, columns, name)
    elif cursor.accept("CHECK"):
        constraint = Constraint(CHECK, name=name, expression=_render(cursor.group()))
    else:
        token = cursor.next()
        raise SchemaParseError(f"unsupported table constraint starting at {token.value!r}")
    cursor.ensure_end()
    return constraint


def _parse_index(cursor: _Cursor, *, unique: bool) -> Index:
    cursor.accept("IF", "NOT", "EXISTS")
    name = cursor.identifier()
    cursor.expect("ON")
    table = cursor.identifier()
    columns = _identifier_list(cursor.group())
    cursor.ensure_end()
    return Index(name, table, columns, unique)
