"""Parse SQL DDL into a normalized, validated schema model.

Pure standard library.  :func:`parse_schema` reads a script of
``CREATE TABLE`` and ``CREATE [UNIQUE] INDEX`` statements and returns an
immutable :class:`Schema`.  Normalization makes two scripts that describe the
same schema compare equal:

- unquoted and quoted identifiers are lower-cased (``"Users"`` -> ``users``);
- column types are upper-cased with whitespace collapsed and common aliases
  folded (``int`` -> ``INTEGER``, ``varchar ( 20 )`` -> ``VARCHAR(20)``);
- inline column constraints (``PRIMARY KEY``, ``UNIQUE``, ``REFERENCES``,
  ``CHECK``) become table-level :class:`Constraint` records, and primary-key
  columns are marked ``NOT NULL``;
- tables and indexes are sorted by name; columns keep declaration order.

:func:`build_schema` validates the model and fails closed with
:class:`SchemaValidationError`, listing every issue found, when it sees:

- ``duplicate_table`` / ``duplicate_column`` / ``duplicate_index``;
- ``duplicate_primary_key``: more than one primary key on a table;
- ``unknown_table`` / ``unknown_column``: an index or constraint naming a
  table or column that does not exist;
- ``invalid_foreign_key``: a foreign key whose target table or columns do not
  exist, whose column count differs from the target's, or whose target
  columns are not covered by a primary key, unique constraint or unique index.

Unsupported syntax raises :class:`DDLParseError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY, CHECK)

TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "DECIMAL": "NUMERIC",
    "CHARACTER VARYING": "VARCHAR",
}

_COLUMN_KEYWORDS = frozenset(
    {"CONSTRAINT", "NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK", "COLLATE"}
)
_TABLE_CONSTRAINT_KEYWORDS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"})
_FK_ACTIONS = ("CASCADE", "RESTRICT", "SET NULL", "SET DEFAULT", "NO ACTION")
_PLAIN_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_$]*\Z")

_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    |(?P<string>'(?:[^']|'')*')
    |(?P<quoted>"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\])
    |(?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    |(?P<number>\d+(?:\.\d+)?)
    |(?P<punct>[(),;.])
    |(?P<op>[-+*/<>=!|:%]+)
    """,
    re.VERBOSE | re.DOTALL,
)


class SchemaError(ValueError):
    """Base class for schema parsing and validation failures."""


class DDLParseError(SchemaError):
    """The DDL text uses syntax this parser does not understand."""


@dataclass(frozen=True)
class ValidationIssue:
    """One reason a schema was rejected."""

    code: str
    table: str
    detail: str


class SchemaValidationError(SchemaError):
    """The schema is structurally invalid; ``issues`` lists every problem."""

    def __init__(self, issues: tuple[ValidationIssue, ...]) -> None:
        self.issues = issues
        super().__init__("; ".join(f"{issue.code}: {issue.detail}" for issue in issues))

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(sorted({issue.code for issue in self.issues}))


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None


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


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    @property
    def primary_key(self) -> tuple[str, ...]:
        return next((c.columns for c in self.constraints if c.kind == PRIMARY_KEY), ())


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False

    @property
    def column_names(self) -> tuple[str, ...]:
        """Indexed column names without ``ASC``/``DESC`` suffixes."""
        return tuple(entry.split(" ")[0] for entry in self.columns)


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()
    _by_name: dict[str, Table] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._by_name.update((table.name, table) for table in self.tables)

    def table(self, name: str) -> Table | None:
        return self._by_name.get(name)

    @property
    def table_names(self) -> tuple[str, ...]:
        return tuple(table.name for table in self.tables)

    def index(self, name: str) -> Index | None:
        return next((index for index in self.indexes if index.name == name), None)


def quote_ident(name: str) -> str:
    """Render an identifier, quoting it only when it is not a plain name."""
    if _PLAIN_IDENTIFIER.match(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def normalize_type(text: str) -> str:
    """Canonical spelling of a column type such as ``varchar ( 20 )``."""
    text = re.sub(r"\s+", " ", text.strip().upper())
    text = re.sub(r"\s*([(),])\s*", r"\1", text)
    base, paren, rest = text.partition("(")
    base = TYPE_ALIASES.get(base.strip(), base.strip())
    return base + paren + rest


# --------------------------------------------------------------------------- tokens


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str

    @property
    def upper(self) -> str:
        return self.text.upper() if self.kind == "word" else ""


def _tokenize(sql: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(sql):
        match = _TOKEN_RE.match(sql, position)
        if match is None:
            raise DDLParseError(f"unexpected character {sql[position]!r} at offset {position}")
        position = match.end()
        if match.lastgroup != "space":
            tokens.append(_Token(match.lastgroup, match.group()))
    return tokens


def _render(tokens: list[_Token]) -> str:
    """Join tokens back into normalized SQL text; ``f (x)`` becomes ``F(x)``."""
    out = ""
    previous: _Token | None = None
    for token in tokens:
        text = token.text.upper() if token.kind == "word" else token.text
        call = token.text == "(" and previous is not None and previous.kind == "word"
        if out and not out.endswith("(") and token.text not in (")", ",") and not call:
            out += " "
        previous = token
        out += text
    return out


def _split_top_level(tokens: list[_Token], separator: str) -> list[list[_Token]]:
    parts: list[list[_Token]] = [[]]
    depth = 0
    for token in tokens:
        if token.text == "(" and token.kind == "punct":
            depth += 1
        elif token.text == ")" and token.kind == "punct":
            depth -= 1
            if depth < 0:
                raise DDLParseError("unbalanced ')'")
        if depth == 0 and token.kind == "punct" and token.text == separator:
            parts.append([])
        else:
            parts[-1].append(token)
    if depth != 0:
        raise DDLParseError("unbalanced '('")
    return [part for part in parts if part]


class _Cursor:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> _Token | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def at_end(self) -> bool:
        return self.pos >= len(self.tokens)

    def next(self) -> _Token:
        token = self.peek()
        if token is None:
            raise DDLParseError("unexpected end of statement")
        self.pos += 1
        return token

    def accept(self, *words: str) -> bool:
        """Consume the keyword sequence ``words`` if it comes next."""
        end = self.pos + len(words)
        if end <= len(self.tokens) and all(
            self.tokens[self.pos + i].upper == word for i, word in enumerate(words)
        ):
            self.pos = end
            return True
        return False

    def expect(self, *words: str) -> None:
        if not self.accept(*words):
            found = self.peek().text if self.peek() else "end of statement"
            raise DDLParseError(f"expected {' '.join(words)}, found {found!r}")

    def identifier(self) -> str:
        token = self.next()
        if token.kind == "word":
            return token.text.lower()
        if token.kind == "quoted":
            inner = token.text[1:-1]
            return (inner.replace('""', '"') if token.text[0] == '"' else inner).lower()
        raise DDLParseError(f"expected identifier, found {token.text!r}")

    def group(self) -> list[_Token]:
        """Consume a parenthesized group and return the tokens inside it."""
        token = self.next()
        if token.text != "(" or token.kind != "punct":
            raise DDLParseError(f"expected '(', found {token.text!r}")
        start, depth = self.pos, 1
        while depth:
            token = self.next()
            if token.kind == "punct":
                depth += {"(": 1, ")": -1}.get(token.text, 0)
        return self.tokens[start : self.pos - 1]

    def at_group(self) -> bool:
        token = self.peek()
        return token is not None and token.kind == "punct" and token.text == "("


def _identifier_list(tokens: list[_Token]) -> tuple[str, ...]:
    names = []
    for part in _split_top_level(tokens, ","):
        cursor = _Cursor(part)
        names.append(cursor.identifier())
        if not cursor.at_end():
            raise DDLParseError(f"expected a column name, found {_render(part)!r}")
    if not names:
        raise DDLParseError("empty column list")
    return tuple(names)


# --------------------------------------------------------------------------- parser


def _parse_references(cursor: _Cursor, columns: tuple[str, ...], name: str | None) -> Constraint:
    ref_table = cursor.identifier()
    ref_columns = _identifier_list(cursor.group()) if cursor.at_group() else ()
    actions: dict[str, str] = {}
    while cursor.accept("ON"):
        event = cursor.next().upper
        if event not in ("DELETE", "UPDATE"):
            raise DDLParseError(f"expected DELETE or UPDATE after ON, found {event!r}")
        action = next((a for a in _FK_ACTIONS if cursor.accept(*a.split())), None)
        if action is None:
            raise DDLParseError(f"unsupported ON {event} action")
        actions[event] = action
    return Constraint(
        kind=FOREIGN_KEY,
        columns=columns,
        name=name,
        ref_table=ref_table,
        ref_columns=ref_columns,
        on_delete=actions.get("DELETE"),
        on_update=actions.get("UPDATE"),
    )


def _parse_column(tokens: list[_Token]) -> tuple[Column, list[Constraint]]:
    cursor = _Cursor(tokens)
    name = cursor.identifier()
    type_tokens: list[_Token] = []
    while not cursor.at_end() and cursor.peek().upper not in _COLUMN_KEYWORDS:
        if cursor.at_group():
            type_tokens.extend([_Token("punct", "("), *cursor.group(), _Token("punct", ")")])
        else:
            type_tokens.append(cursor.next())
    if not type_tokens:
        raise DDLParseError(f"column {name!r} has no type")

    nullable, default = True, None
    constraints: list[Constraint] = []
    constraint_name: str | None = None
    while not cursor.at_end():
        if cursor.accept("CONSTRAINT"):
            constraint_name = cursor.identifier()
            continue
        if cursor.accept("NOT", "NULL"):
            nullable = False
        elif cursor.accept("NULL"):
            nullable = True
        elif cursor.accept("DEFAULT"):
            expression: list[_Token] = []
            while not cursor.at_end() and cursor.peek().upper not in _COLUMN_KEYWORDS - {"NULL"}:
                if cursor.at_group():
                    expression.extend([_Token("punct", "("), *cursor.group(), _Token("punct", ")")])
                else:
                    expression.append(cursor.next())
            if not expression:
                raise DDLParseError(f"column {name!r} has an empty DEFAULT")
            default = _render(expression)
        elif cursor.accept("PRIMARY", "KEY"):
            constraints.append(Constraint(PRIMARY_KEY, (name,), constraint_name))
            nullable = False
        elif cursor.accept("UNIQUE"):
            constraints.append(Constraint(UNIQUE, (name,), constraint_name))
        elif cursor.accept("REFERENCES"):
            constraints.append(_parse_references(cursor, (name,), constraint_name))
        elif cursor.accept("CHECK"):
            constraints.append(Constraint(CHECK, (), constraint_name, expression=_render(cursor.group())))
        else:
            raise DDLParseError(f"unsupported column clause {cursor.peek().text!r} on {name!r}")
        constraint_name = None
    column = Column(name, normalize_type(_render(type_tokens)), nullable, default)
    return column, constraints


def _parse_table_constraint(tokens: list[_Token]) -> Constraint:
    cursor = _Cursor(tokens)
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
        constraint = Constraint(CHECK, (), name, expression=_render(cursor.group()))
    else:
        raise DDLParseError(f"unsupported table constraint {_render(tokens)!r}")
    if not cursor.at_end():
        raise DDLParseError(f"unexpected {cursor.peek().text!r} after table constraint")
    return constraint


def _parse_create_table(cursor: _Cursor) -> Table:
    cursor.accept("IF", "NOT", "EXISTS")
    name = cursor.identifier()
    elements = _split_top_level(cursor.group(), ",")
    if not cursor.at_end():
        raise DDLParseError(f"unexpected {cursor.peek().text!r} after CREATE TABLE {name}")
    columns: list[Column] = []
    constraints: list[Constraint] = []
    for element in elements:
        if element[0].upper in _TABLE_CONSTRAINT_KEYWORDS:
            constraints.append(_parse_table_constraint(element))
        else:
            column, inline = _parse_column(element)
            columns.append(column)
            constraints.extend(inline)
    primary_key = {col for c in constraints if c.kind == PRIMARY_KEY for col in c.columns}
    columns = [
        Column(c.name, c.data_type, False, c.default) if c.name in primary_key else c
        for c in columns
    ]
    return Table(name, tuple(columns), tuple(constraints))


def _parse_create_index(cursor: _Cursor, unique: bool) -> Index:
    cursor.accept("IF", "NOT", "EXISTS")
    name = cursor.identifier()
    cursor.expect("ON")
    table = cursor.identifier()
    entries = []
    for part in _split_top_level(cursor.group(), ","):
        entry = _Cursor(part)
        column = entry.identifier()
        direction = next((d for d in ("ASC", "DESC") if entry.accept(d)), "ASC")
        if not entry.at_end():
            raise DDLParseError(f"unsupported index entry {_render(part)!r} in {name!r}")
        entries.append(column if direction == "ASC" else f"{column} DESC")
    if not cursor.at_end():
        raise DDLParseError(f"unexpected {cursor.peek().text!r} after CREATE INDEX {name}")
    return Index(name, table, tuple(entries), unique)


def parse_ddl(sql: str) -> tuple[list[Table], list[Index]]:
    """Parse DDL statements without validating them."""
    tables: list[Table] = []
    indexes: list[Index] = []
    for statement in _split_top_level(_tokenize(sql), ";"):
        cursor = _Cursor(statement)
        cursor.expect("CREATE")
        unique = cursor.accept("UNIQUE")
        if not unique and cursor.accept("TABLE"):
            tables.append(_parse_create_table(cursor))
        elif cursor.accept("INDEX"):
            indexes.append(_parse_create_index(cursor, unique))
        else:
            raise DDLParseError(f"unsupported statement {_render(statement[:3])!r}")
    return tables, indexes


def parse_schema(sql: str) -> Schema:
    """Parse and validate a DDL script into a normalized :class:`Schema`."""
    return build_schema(*parse_ddl(sql))


# --------------------------------------------------------------------------- validation


def _validate(tables: list[Table], indexes: list[Index]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    by_name: dict[str, Table] = {}
    for table in tables:
        if table.name in by_name:
            issues.append(ValidationIssue("duplicate_table", table.name, f"table {table.name!r} is defined twice"))
        by_name.setdefault(table.name, table)
        seen: set[str] = set()
        for column in table.columns:
            if column.name in seen:
                issues.append(
                    ValidationIssue("duplicate_column", table.name, f"column {table.name}.{column.name} is defined twice")
                )
            seen.add(column.name)
        if sum(c.kind == PRIMARY_KEY for c in table.constraints) > 1:
            issues.append(ValidationIssue("duplicate_primary_key", table.name, f"table {table.name!r} has several primary keys"))
        for constraint in table.constraints:
            for column in constraint.columns:
                if column not in seen:
                    issues.append(
                        ValidationIssue(
                            "unknown_column", table.name, f"{constraint.kind} on {table.name!r} names unknown column {column!r}"
                        )
                    )

    index_names: set[str] = set()
    unique_keys: dict[str, set[frozenset[str]]] = {
        name: {frozenset(c.columns) for c in table.constraints if c.kind in (PRIMARY_KEY, UNIQUE)}
        for name, table in by_name.items()
    }
    for index in indexes:
        if index.name in index_names:
            issues.append(ValidationIssue("duplicate_index", index.table, f"index {index.name!r} is defined twice"))
        index_names.add(index.name)
        table = by_name.get(index.table)
        if table is None:
            issues.append(ValidationIssue("unknown_table", index.table, f"index {index.name!r} is on unknown table {index.table!r}"))
            continue
        for column in index.column_names:
            if table.column(column) is None:
                issues.append(
                    ValidationIssue("unknown_column", index.table, f"index {index.name!r} names unknown column {column!r}")
                )
        if index.unique:
            unique_keys[index.table].add(frozenset(index.column_names))

    for table in by_name.values():
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                problem = _foreign_key_problem(constraint, by_name, unique_keys)
                if problem:
                    issues.append(ValidationIssue("invalid_foreign_key", table.name, f"foreign key on {table.name!r}: {problem}"))
    return issues


def _foreign_key_problem(
    constraint: Constraint, tables: dict[str, Table], unique_keys: dict[str, set[frozenset[str]]]
) -> str | None:
    target = tables.get(constraint.ref_table)
    if target is None:
        return f"target table {constraint.ref_table!r} does not exist"
    ref_columns = constraint.ref_columns or target.primary_key
    if not ref_columns:
        return f"target table {target.name!r} has no primary key to reference"
    missing = [column for column in ref_columns if target.column(column) is None]
    if missing:
        return f"target column(s) {', '.join(missing)} missing from {target.name!r}"
    if len(ref_columns) != len(constraint.columns):
        return f"{len(constraint.columns)} column(s) reference {len(ref_columns)} target column(s)"
    if frozenset(ref_columns) not in unique_keys[target.name]:
        return f"target column(s) {', '.join(ref_columns)} of {target.name!r} are not a primary key or unique"
    return None


def build_schema(tables: list[Table], indexes: list[Index] = ()) -> Schema:
    """Validate ``tables`` and ``indexes`` and return a sorted :class:`Schema`.

    Raises :class:`SchemaValidationError` listing every issue when invalid.
    """
    issues = _validate(list(tables), list(indexes))
    if issues:
        raise SchemaValidationError(tuple(issues))
    return Schema(
        tuple(sorted(tables, key=lambda table: table.name)),
        tuple(sorted(indexes, key=lambda index: index.name)),
    )
