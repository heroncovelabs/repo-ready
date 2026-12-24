"""Parse SQL DDL into a normalized, validated table/column/index/constraint model.

Pure standard library.  :func:`parse_ddl` reads a script of ``CREATE TABLE``
and ``CREATE [UNIQUE] INDEX`` statements and returns a :class:`Schema`.

Normalization rules, so equal schemas compare equal regardless of spelling:

* Unquoted identifiers are lower-cased; quoted ones (``"x"``, ```x```,
  ``[x]``) keep their exact spelling.
* Column types are upper-cased with canonical spacing and common aliases
  folded (``int`` -> ``INTEGER``, ``character varying(20)`` ->
  ``VARCHAR(20)``, ...).
* ``DEFAULT`` and ``CHECK`` expressions keep their tokens; unquoted words are
  lower-cased and whitespace is collapsed.
* Column-level ``PRIMARY KEY``, ``UNIQUE``, ``CHECK`` and ``REFERENCES``
  become table constraints.  Unnamed constraints get PostgreSQL-style names
  (``users_pkey``, ``users_email_key``, ``orders_user_id_fkey``,
  ``users_age_check``).  Primary-key columns are ``NOT NULL``.
* ``REFERENCES t`` without a column list targets the primary key of ``t``.
* Tables, constraints and indexes are sorted by name; columns keep their
  declaration order.

Constructing a :class:`Schema` validates it and fails closed with a
:class:`SchemaValidationError` whose ``code`` is one of
:data:`VALIDATION_CODES`.  Malformed or unsupported SQL raises
:class:`DdlParseError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import NamedTuple

__all__ = [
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
    "parse_ddl",
    "quote_ident",
    "render_column",
    "render_constraint",
    "render_create_index",
    "render_create_table",
]

CONSTRAINT_KINDS = ("primary_key", "unique", "foreign_key", "check")

VALIDATION_CODES = (
    "duplicate_table",
    "duplicate_column",
    "duplicate_constraint",
    "duplicate_primary_key",
    "duplicate_index",
    "empty_table",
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
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "DECIMAL": "NUMERIC",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
}

# Words that end a column type or a DEFAULT expression inside a column definition.
_COLUMN_KEYWORDS = frozenset(
    {"CONSTRAINT", "NOT", "NULL", "PRIMARY", "UNIQUE", "DEFAULT", "CHECK", "REFERENCES"}
)

_FK_ACTIONS = (
    ("CASCADE",),
    ("RESTRICT",),
    ("NO", "ACTION"),
    ("SET", "NULL"),
    ("SET", "DEFAULT"),
)

_PLAIN_IDENT = re.compile(r"[a-z_][a-z0-9_]*")

_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    | (?P<quoted>"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\])
    | (?P<string>'(?:[^']|'')*')
    | (?P<number>\d+(?:\.\d+)?)
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<punct>[(),;])
    | (?P<op>\S)
    """,
    re.DOTALL | re.VERBOSE,
)


class SchemaError(ValueError):
    """Base class for DDL parse and schema validation failures."""


class DdlParseError(SchemaError):
    """The DDL text is malformed or uses an unsupported statement."""


class SchemaValidationError(SchemaError):
    """The schema is structurally invalid; ``code`` names the rule broken."""

    def __init__(self, code: str, subject: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.subject = subject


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
    columns: tuple[str, ...] = ()
    expression: str | None = None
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
        return next((c for c in self.columns if c.name == name), None)

    @property
    def primary_key(self) -> Constraint | None:
        return next((c for c in self.constraints if c.kind == "primary_key"), None)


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
    _by_name: dict[str, Table] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate(self.tables, self.indexes)
        object.__setattr__(self, "tables", tuple(sorted(self.tables, key=lambda t: t.name)))
        object.__setattr__(self, "indexes", tuple(sorted(self.indexes, key=lambda i: i.name)))
        object.__setattr__(self, "_by_name", {t.name: t for t in self.tables})

    def table(self, name: str) -> Table | None:
        return self._by_name.get(name)


# --------------------------------------------------------------------------- rendering


def quote_ident(name: str) -> str:
    """Return ``name`` as SQL, double-quoting it unless it is a plain identifier."""
    if _PLAIN_IDENT.fullmatch(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def _ident_list(names: tuple[str, ...]) -> str:
    return "(" + ", ".join(quote_ident(n) for n in names) + ")"


def render_column(column: Column) -> str:
    parts = [quote_ident(column.name), column.data_type]
    if not column.nullable:
        parts.append("NOT NULL")
    if column.default is not None:
        parts.append(f"DEFAULT {column.default}")
    return " ".join(parts)


def render_constraint(constraint: Constraint) -> str:
    head = f"CONSTRAINT {quote_ident(constraint.name)}"
    if constraint.kind == "primary_key":
        return f"{head} PRIMARY KEY {_ident_list(constraint.columns)}"
    if constraint.kind == "unique":
        return f"{head} UNIQUE {_ident_list(constraint.columns)}"
    if constraint.kind == "check":
        return f"{head} CHECK ({constraint.expression})"
    sql = (
        f"{head} FOREIGN KEY {_ident_list(constraint.columns)} "
        f"REFERENCES {quote_ident(constraint.ref_table or '')} "
        f"{_ident_list(constraint.ref_columns)}"
    )
    if constraint.on_delete:
        sql += f" ON DELETE {constraint.on_delete}"
    if constraint.on_update:
        sql += f" ON UPDATE {constraint.on_update}"
    return sql


def render_create_table(table: Table) -> str:
    items = [render_column(c) for c in table.columns]
    items += [render_constraint(c) for c in table.constraints]
    return f"CREATE TABLE {quote_ident(table.name)} ({', '.join(items)});"


def render_create_index(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return (
        f"CREATE {unique}INDEX {quote_ident(index.name)} "
        f"ON {quote_ident(index.table)} {_ident_list(index.columns)};"
    )


# --------------------------------------------------------------------------- validation


def _fail(code: str, subject: str, message: str) -> None:
    raise SchemaValidationError(code, subject, message)


def _validate(tables: tuple[Table, ...], indexes: tuple[Index, ...]) -> None:
    by_name: dict[str, Table] = {}
    for table in tables:
        if table.name in by_name:
            _fail("duplicate_table", table.name, f"table {table.name!r} is defined more than once")
        by_name[table.name] = table

    for table in sorted(tables, key=lambda t: t.name):
        _validate_table(table)
    for table in sorted(tables, key=lambda t: t.name):
        for constraint in table.constraints:
            if constraint.kind == "foreign_key":
                _validate_foreign_key(table, constraint, by_name, indexes)

    seen: set[str] = set()
    for index in sorted(indexes, key=lambda i: (i.name, i.table)):
        if index.name in seen:
            _fail("duplicate_index", index.name, f"index {index.name!r} is defined more than once")
        seen.add(index.name)
        table = by_name.get(index.table)
        if table is None:
            _fail("unknown_table", index.name, f"index {index.name!r} is on unknown table {index.table!r}")
        _require_columns(table, index.columns, f"index {index.name!r}")


def _validate_table(table: Table) -> None:
    if not table.columns:
        _fail("empty_table", table.name, f"table {table.name!r} has no columns")
    names: set[str] = set()
    for column in table.columns:
        if column.name in names:
            _fail(
                "duplicate_column",
                f"{table.name}.{column.name}",
                f"column {column.name!r} appears more than once in table {table.name!r}",
            )
        names.add(column.name)

    constraint_names: set[str] = set()
    primary_keys = 0
    for constraint in table.constraints:
        if constraint.name in constraint_names:
            _fail(
                "duplicate_constraint",
                f"{table.name}.{constraint.name}",
                f"constraint {constraint.name!r} appears more than once in table {table.name!r}",
            )
        constraint_names.add(constraint.name)
        if constraint.kind == "primary_key":
            primary_keys += 1
            if primary_keys > 1:
                _fail("duplicate_primary_key", table.name, f"table {table.name!r} has more than one primary key")
        _require_columns(table, constraint.columns, f"constraint {constraint.name!r}")


def _require_columns(table: Table, columns: tuple[str, ...], owner: str) -> None:
    for name in columns:
        if table.column(name) is None:
            _fail("unknown_column", f"{table.name}.{name}", f"{owner} uses unknown column {table.name}.{name}")


def _validate_foreign_key(
    table: Table,
    fk: Constraint,
    by_name: dict[str, Table],
    indexes: tuple[Index, ...],
) -> None:
    subject = f"{table.name}.{fk.name}"
    target = by_name.get(fk.ref_table or "")
    if target is None:
        _fail("invalid_foreign_key", subject, f"foreign key {fk.name!r} references unknown table {fk.ref_table!r}")
    if not fk.ref_columns:
        _fail(
            "invalid_foreign_key",
            subject,
            f"foreign key {fk.name!r} names no columns and {target.name!r} has no primary key",
        )
    if len(fk.ref_columns) != len(fk.columns):
        _fail("invalid_foreign_key", subject, f"foreign key {fk.name!r} has mismatched column counts")
    for name in fk.ref_columns:
        if target.column(name) is None:
            _fail(
                "invalid_foreign_key",
                subject,
                f"foreign key {fk.name!r} references unknown column {target.name}.{name}",
            )
    keys = {frozenset(c.columns) for c in target.constraints if c.kind in ("primary_key", "unique")}
    keys |= {frozenset(i.columns) for i in indexes if i.unique and i.table == target.name}
    if frozenset(fk.ref_columns) not in keys:
        _fail(
            "invalid_foreign_key",
            subject,
            f"foreign key {fk.name!r} target {target.name}{_ident_list(fk.ref_columns)} "
            "is not a primary key or unique key",
        )


# --------------------------------------------------------------------------- parsing


class _Token(NamedTuple):
    kind: str
    value: str
    start: int
    end: int


def _tokenize(sql: str) -> list[_Token]:
    tokens = []
    for match in _TOKEN_RE.finditer(sql):
        kind = match.lastgroup or ""
        if kind != "space":
            tokens.append(_Token(kind, match.group(), match.start(), match.end()))
    return tokens


def _unquote(token: _Token) -> str:
    if token.kind == "word":
        return token.value.lower()
    if token.value[0] == '"':
        return token.value[1:-1].replace('""', '"')
    return token.value[1:-1]


@dataclass
class _PendingConstraint:
    name: str | None
    default_name: str
    constraint: Constraint


class _Parser:
    def __init__(self, sql: str) -> None:
        self.tokens = _tokenize(sql)
        self.pos = 0

    # -- token helpers

    def _peek(self, offset: int = 0) -> _Token | None:
        index = self.pos + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def _error(self, expected: str) -> DdlParseError:
        token = self._peek()
        found = repr(token.value) if token else "end of input"
        where = f" at offset {token.start}" if token else ""
        return DdlParseError(f"expected {expected}, found {found}{where}")

    def _is_keyword(self, word: str, offset: int = 0) -> bool:
        token = self._peek(offset)
        return token is not None and token.kind == "word" and token.value.upper() == word

    def _accept(self, *words: str) -> bool:
        if all(self._is_keyword(w, i) for i, w in enumerate(words)):
            self.pos += len(words)
            return True
        return False

    def _expect(self, *words: str) -> None:
        if not self._accept(*words):
            raise self._error(" ".join(words))

    def _is_punct(self, value: str) -> bool:
        token = self._peek()
        return token is not None and token.kind == "punct" and token.value == value

    def _accept_punct(self, value: str) -> bool:
        if self._is_punct(value):
            self.pos += 1
            return True
        return False

    def _expect_punct(self, value: str) -> None:
        if not self._accept_punct(value):
            raise self._error(repr(value))

    def _identifier(self) -> str:
        token = self._peek()
        if token is None or token.kind not in ("word", "quoted"):
            raise self._error("identifier")
        self.pos += 1
        return _unquote(token)

    def _identifier_list(self) -> tuple[str, ...]:
        self._expect_punct("(")
        names = [self._identifier()]
        while self._accept_punct(","):
            names.append(self._identifier())
        self._expect_punct(")")
        return tuple(names)

    def _balanced(self) -> list[_Token]:
        """Consume a parenthesised group and return the tokens inside it."""
        self._expect_punct("(")
        start, depth = self.pos, 1
        while depth:
            token = self._peek()
            if token is None:
                raise self._error("')'")
            if token.kind == "punct" and token.value in "()":
                depth += 1 if token.value == "(" else -1
            self.pos += 1
        return self.tokens[start : self.pos - 1]

    def _expression_until_keyword(self) -> list[_Token]:
        """Consume at least one token, stopping at a column keyword or list end."""
        start, depth = self.pos, 0
        while (token := self._peek()) is not None:
            if token.kind == "punct" and token.value in ",;)" and depth == 0:
                break
            if self.pos > start and depth == 0 and token.kind == "word" and token.value.upper() in _COLUMN_KEYWORDS:
                break
            if token.kind == "punct" and token.value == "(":
                depth += 1
            elif token.kind == "punct" and token.value == ")":
                depth -= 1
            self.pos += 1
        if self.pos == start:
            raise self._error("expression")
        return self.tokens[start : self.pos]

    # -- statements

    def parse(self) -> tuple[list[Table], list[Index]]:
        tables: list[Table] = []
        indexes: list[Index] = []
        while self._peek() is not None:
            if self._accept_punct(";"):
                continue
            self._expect("CREATE")
            unique = self._accept("UNIQUE")
            if not unique and self._accept("TABLE"):
                tables.append(self._create_table())
            elif self._accept("INDEX"):
                indexes.append(self._create_index(unique))
            else:
                raise self._error("TABLE or INDEX after CREATE")
            if self._peek() is not None:
                self._expect_punct(";")
        return tables, indexes

    def _create_index(self, unique: bool) -> Index:
        self._accept("IF", "NOT", "EXISTS")
        name = self._identifier()
        self._expect("ON")
        table = self._identifier()
        return Index(name=name, table=table, columns=self._identifier_list(), unique=unique)

    def _create_table(self) -> Table:
        self._accept("IF", "NOT", "EXISTS")
        name = self._identifier()
        columns: list[Column] = []
        pending: list[_PendingConstraint] = []
        self._expect_punct("(")
        while True:
            if any(self._is_keyword(w) for w in ("CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK")):
                pending.append(self._table_constraint(name))
            else:
                columns.append(self._column(name, pending))
            if not self._accept_punct(","):
                break
        self._expect_punct(")")
        pk_columns = {col for p in pending if p.constraint.kind == "primary_key" for col in p.constraint.columns}
        columns = [replace(c, nullable=False) if c.name in pk_columns else c for c in columns]
        return Table(name=name, columns=tuple(columns), constraints=_name_constraints(pending))

    def _column(self, table: str, pending: list[_PendingConstraint]) -> Column:
        name = self._identifier()
        data_type = _normalize_type(self._expression_until_keyword())
        nullable, default = True, None
        while not (self._peek() is None or self._is_punct(",") or self._is_punct(")")):
            constraint_name = self._identifier() if self._accept("CONSTRAINT") else None
            if self._accept("NOT", "NULL"):
                nullable = False
            elif self._accept("NULL"):
                nullable = True
            elif self._accept("DEFAULT"):
                default = _normalize_expression(self._expression_until_keyword())
            elif self._accept("PRIMARY", "KEY"):
                nullable = False
                pending.append(
                    _PendingConstraint(constraint_name, f"{table}_pkey", Constraint("", "primary_key", (name,)))
                )
            elif self._accept("UNIQUE"):
                pending.append(
                    _PendingConstraint(constraint_name, f"{table}_{name}_key", Constraint("", "unique", (name,)))
                )
            elif self._accept("CHECK"):
                expression = _normalize_expression(self._balanced())
                pending.append(
                    _PendingConstraint(
                        constraint_name, f"{table}_{name}_check", Constraint("", "check", expression=expression)
                    )
                )
            elif self._accept("REFERENCES"):
                fk = self._references((name,))
                pending.append(_PendingConstraint(constraint_name, f"{table}_{name}_fkey", fk))
            else:
                raise self._error(f"column constraint for {table}.{name}")
        return Column(name=name, data_type=data_type, nullable=nullable, default=default)

    def _table_constraint(self, table: str) -> _PendingConstraint:
        name = self._identifier() if self._accept("CONSTRAINT") else None
        if self._accept("PRIMARY", "KEY"):
            return _PendingConstraint(name, f"{table}_pkey", Constraint("", "primary_key", self._identifier_list()))
        if self._accept("UNIQUE"):
            columns = self._identifier_list()
            return _PendingConstraint(name, f"{table}_{'_'.join(columns)}_key", Constraint("", "unique", columns))
        if self._accept("FOREIGN", "KEY"):
            columns = self._identifier_list()
            self._expect("REFERENCES")
            return _PendingConstraint(name, f"{table}_{'_'.join(columns)}_fkey", self._references(columns))
        if self._accept("CHECK"):
            expression = _normalize_expression(self._balanced())
            return _PendingConstraint(name, f"{table}_check", Constraint("", "check", expression=expression))
        raise self._error("PRIMARY KEY, UNIQUE, FOREIGN KEY or CHECK")

    def _references(self, columns: tuple[str, ...]) -> Constraint:
        ref_table = self._identifier()
        ref_columns = self._identifier_list() if self._is_punct("(") else ()
        actions: dict[str, str] = {}
        while self._accept("ON"):
            event = "on_delete" if self._accept("DELETE") else None
            if event is None:
                self._expect("UPDATE")
                event = "on_update"
            action = next((a for a in _FK_ACTIONS if self._accept(*a)), None)
            if action is None:
                raise self._error("referential action")
            actions[event] = " ".join(action)
        return Constraint(
            "", "foreign_key", columns, ref_table=ref_table, ref_columns=ref_columns, **actions
        )


def _name_constraints(pending: list[_PendingConstraint]) -> tuple[Constraint, ...]:
    """Assign explicit names first, then unique generated names in declaration order."""
    used = {p.name for p in pending if p.name}
    named: list[Constraint] = []
    for item in pending:
        name = item.name
        if name is None:
            name, suffix = item.default_name, 1
            while name in used:
                name = f"{item.default_name}{suffix}"
                suffix += 1
            used.add(name)
        named.append(replace(item.constraint, name=name))
    return tuple(sorted(named, key=lambda c: c.name))


def _join_tokens(tokens: list[_Token], text: list[str]) -> str:
    """Join ``text`` (one entry per token) keeping a single space where the source had a gap."""
    out = ""
    for i, value in enumerate(text):
        if i and tokens[i].start > tokens[i - 1].end:
            out += " "
        out += value
    return out


def _normalize_expression(tokens: list[_Token]) -> str:
    return _join_tokens(tokens, [t.value.lower() if t.kind == "word" else t.value for t in tokens])


def _normalize_type(tokens: list[_Token]) -> str:
    words: list[str] = []
    suffix = ""
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.kind == "punct" and token.value == "(":
            close = next(j for j in range(i, len(tokens)) if tokens[j].value == ")")
            args = "".join(t.value for t in tokens[i + 1 : close]).split(",")
            suffix += "(" + ",".join(a.strip() for a in args) + ")"
            i = close + 1
            continue
        if token.kind not in ("word", "number"):
            raise DdlParseError(f"unexpected {token.value!r} in column type at offset {token.start}")
        if suffix:
            suffix += " " + token.value.upper()
        else:
            words.append(token.value.upper())
        i += 1
    base = " ".join(words)
    return _TYPE_ALIASES.get(base, base) + suffix


def _resolve_foreign_keys(tables: list[Table]) -> list[Table]:
    """Point ``REFERENCES t`` without a column list at the primary key of ``t``."""
    primary_keys = {t.name: t.primary_key.columns for t in tables if t.primary_key}
    resolved = []
    for table in tables:
        constraints = tuple(
            replace(c, ref_columns=primary_keys.get(c.ref_table or "", ()))
            if c.kind == "foreign_key" and not c.ref_columns
            else c
            for c in table.constraints
        )
        resolved.append(replace(table, constraints=constraints))
    return resolved


def parse_ddl(sql: str) -> Schema:
    """Parse a DDL script into a validated :class:`Schema`."""
    tables, indexes = _Parser(sql).parse()
    return Schema(tables=tuple(_resolve_foreign_keys(tables)), indexes=tuple(indexes))
