"""Structured DDL parser and normalized SQL schema model.

Pure standard library and purely static: DDL text is tokenised with a small
scanner and never executed.

:func:`parse_ddl` turns ``CREATE TABLE`` and ``CREATE [UNIQUE] INDEX``
statements into an immutable, normalized :class:`Schema`:

- unquoted identifiers are folded to lower case, quoted identifiers
  (``"Name"`` or ```Name```) keep their exact spelling;
- column types are normalized to a canonical upper-case spelling with
  common aliases collapsed (``INT`` and ``INT4`` become ``INTEGER``,
  ``CHARACTER VARYING(20)`` becomes ``VARCHAR(20)``, ``BOOL`` becomes
  ``BOOLEAN`` ...), so cosmetic differences never show up as schema changes;
- inline column constraints (``PRIMARY KEY``, ``UNIQUE``, ``REFERENCES``,
  ``CHECK``) are lifted into named table-level :class:`Constraint` objects.
  Unnamed constraints get deterministic names: ``pk_<table>``,
  ``uq_<table>_<cols>``, ``fk_<table>_<cols>`` and ``ck_<table>_<n>``;
- tables, columns-by-name lookups, indexes and constraints are stored in
  sorted tuples so two equal schemas always compare and render equal.

Every parsed or hand-built schema is checked by :func:`validate_schema`,
which fails closed with :class:`SchemaValidationError` (carrying a stable
``code``) on duplicate table, column, index or constraint names, on indexes or
constraints naming unknown columns, and on foreign keys whose target table or
columns do not exist.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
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
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "build_schema",
    "normalize_type",
    "parse_ddl",
    "quote_identifier",
    "render_column",
    "render_constraint",
    "render_create_index",
    "render_create_table",
    "validate_schema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY, CHECK)

VALIDATION_CODES = (
    "parse_error",
    "duplicate_table",
    "duplicate_column",
    "duplicate_index",
    "duplicate_constraint",
    "unknown_table",
    "unknown_column",
    "invalid_foreign_key",
    "multiple_primary_keys",
    "empty_table",
)


class SchemaValidationError(ValueError):
    """Raised when DDL cannot be parsed or a schema is internally inconsistent.

    ``code`` is one of :data:`VALIDATION_CODES`; ``subject`` names the
    offending object (for example ``"users.email"``).
    """

    def __init__(self, code: str, message: str, subject: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.subject = subject
        self.message = message

    def __reduce__(self):  # keep picklable with the custom signature
        return (type(self), (self.code, self.message, self.subject))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    nullable: bool = True
    default: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "type", normalize_type(self.type))


@dataclass(frozen=True)
class Constraint:
    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    expression: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in CONSTRAINT_KINDS:
            raise SchemaValidationError(
                "parse_error", f"unknown constraint kind {self.kind!r}", self.name
            )
        object.__setattr__(self, "columns", tuple(self.columns))
        object.__setattr__(self, "ref_columns", tuple(self.ref_columns))


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", tuple(self.columns))


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", tuple(self.columns))
        object.__setattr__(
            self, "constraints", tuple(sorted(self.constraints, key=_constraint_key))
        )

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    def column(self, name: str) -> Column | None:
        for col in self.columns:
            if col.name == name:
                return col
        return None

    def constraint(self, name: str) -> Constraint | None:
        for con in self.constraints:
            if con.name == name:
                return con
        return None

    @property
    def primary_key(self) -> tuple[str, ...]:
        for con in self.constraints:
            if con.kind == PRIMARY_KEY:
                return con.columns
        return ()


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()
    _by_name: dict = field(default_factory=dict, compare=False, repr=False, hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tables", tuple(sorted(self.tables, key=lambda t: t.name)))
        object.__setattr__(
            self, "indexes", tuple(sorted(self.indexes, key=lambda i: (i.table, i.name)))
        )
        object.__setattr__(self, "_by_name", {t.name: t for t in self.tables})

    @property
    def table_names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.tables)

    def table(self, name: str) -> Table | None:
        return self._by_name.get(name)

    def index(self, name: str) -> Index | None:
        for idx in self.indexes:
            if idx.name == name:
                return idx
        return None

    def indexes_for(self, table: str) -> tuple[Index, ...]:
        return tuple(i for i in self.indexes if i.table == table)


def _constraint_key(con: Constraint) -> tuple[int, str]:
    return (CONSTRAINT_KINDS.index(con.kind), con.name)


# ---------------------------------------------------------------------------
# Type normalization
# ---------------------------------------------------------------------------

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INTEGER": "INTEGER",
    "MEDIUMINT": "INTEGER",
    "INT2": "SMALLINT",
    "SMALLINT": "SMALLINT",
    "TINYINT": "SMALLINT",
    "INT8": "BIGINT",
    "BIGINT": "BIGINT",
    "SERIAL": "SERIAL",
    "SERIAL4": "SERIAL",
    "BIGSERIAL": "BIGSERIAL",
    "SERIAL8": "BIGSERIAL",
    "BOOL": "BOOLEAN",
    "BOOLEAN": "BOOLEAN",
    "CHARACTER VARYING": "VARCHAR",
    "VARCHAR": "VARCHAR",
    "CHARACTER": "CHAR",
    "CHAR": "CHAR",
    "BPCHAR": "CHAR",
    "TEXT": "TEXT",
    "DECIMAL": "NUMERIC",
    "NUMERIC": "NUMERIC",
    "FLOAT4": "REAL",
    "REAL": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "DOUBLE": "DOUBLE PRECISION",
    "DOUBLE PRECISION": "DOUBLE PRECISION",
    "FLOAT": "DOUBLE PRECISION",
    "TIMESTAMP WITHOUT TIME ZONE": "TIMESTAMP",
    "TIMESTAMP WITH TIME ZONE": "TIMESTAMPTZ",
    "TIMESTAMPTZ": "TIMESTAMPTZ",
    "TIME WITHOUT TIME ZONE": "TIME",
    "TIME WITH TIME ZONE": "TIMETZ",
}

_TYPE_RE = re.compile(r"^(?P<base>[A-Z_][A-Z0-9_ ]*?)\s*(?:\((?P<args>[^()]*)\))?\s*(?P<suffix>(?:\[\s*\])*)$")


def normalize_type(raw: str) -> str:
    """Return the canonical spelling of a SQL column type."""
    text = " ".join(str(raw).strip().upper().split())
    text = re.sub(r"\s*\(\s*", "(", text)
    text = re.sub(r"\s*\)", ")", text)
    text = re.sub(r"\s*,\s*", ",", text)
    if not text:
        raise SchemaValidationError("parse_error", "empty column type")
    # Handle "TIMESTAMP(3) WITH TIME ZONE" style by moving args to the end.
    m = re.match(r"^(TIMESTAMP|TIME)\((\d+)\) (WITH(?:OUT)? TIME ZONE)$", text)
    if m:
        text = f"{m.group(1)} {m.group(3)}({m.group(2)})"
    m = _TYPE_RE.match(text)
    if not m:
        return text
    base = m.group("base").strip()
    args = m.group("args")
    suffix = (m.group("suffix") or "").replace(" ", "")
    base = _TYPE_ALIASES.get(base, base)
    if base == "INTEGER" and args is not None and not _is_textual_args(args):
        # MySQL display widths such as INT(11) carry no storage meaning.
        args = None
    out = base if args is None else f"{base}({args})"
    return out + suffix


def _is_textual_args(args: str) -> bool:
    return not all(part.strip().isdigit() for part in args.split(","))


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Tok:
    kind: str  # word | qident | string | number | punct | op
    value: str
    line: int

    def is_word(self, *words: str) -> bool:
        return self.kind == "word" and self.value.upper() in words


def _tokenize(text: str) -> list[_Tok]:
    toks: list[_Tok] = []
    i = 0
    n = len(text)
    line = 1
    while i < n:
        ch = text[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch.isspace():
            i += 1
            continue
        if text.startswith("--", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j < 0:
                raise SchemaValidationError("parse_error", f"unterminated comment at line {line}")
            line += text.count("\n", i, j)
            i = j + 2
            continue
        if ch in "\"`":
            j = i + 1
            buf = []
            while True:
                if j >= n:
                    raise SchemaValidationError(
                        "parse_error", f"unterminated quoted identifier at line {line}"
                    )
                if text[j] == ch:
                    if j + 1 < n and text[j + 1] == ch:
                        buf.append(ch)
                        j += 2
                        continue
                    break
                buf.append(text[j])
                j += 1
            value = "".join(buf)
            if not value:
                raise SchemaValidationError("parse_error", f"empty quoted identifier at line {line}")
            toks.append(_Tok("qident", value, line))
            line += value.count("\n")
            i = j + 1
            continue
        if ch == "'":
            j = i + 1
            while True:
                if j >= n:
                    raise SchemaValidationError(
                        "parse_error", f"unterminated string literal at line {line}"
                    )
                if text[j] == "'":
                    if j + 1 < n and text[j + 1] == "'":
                        j += 2
                        continue
                    break
                j += 1
            raw = text[i : j + 1]
            toks.append(_Tok("string", raw, line))
            line += raw.count("\n")
            i = j + 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and text[i + 1].isdigit()):
            m = re.match(r"\d*\.?\d+(?:[eE][+-]?\d+)?", text[i:])
            assert m is not None
            toks.append(_Tok("number", m.group(0), line))
            i += len(m.group(0))
            continue
        if ch.isalpha() or ch == "_":
            m = re.match(r"[A-Za-z_][A-Za-z0-9_$]*", text[i:])
            assert m is not None
            toks.append(_Tok("word", m.group(0), line))
            i += len(m.group(0))
            continue
        if ch in "(),;.[]":
            toks.append(_Tok("punct", ch, line))
            i += 1
            continue
        m = re.match(r"::|<>|<=|>=|!=|\|\||[-+*/%<>=!~^&|:]", text[i:])
        if m:
            toks.append(_Tok("op", m.group(0), line))
            i += len(m.group(0))
            continue
        raise SchemaValidationError("parse_error", f"unexpected character {ch!r} at line {line}")
    return toks


def _split_statements(toks: list[_Tok]) -> list[list[_Tok]]:
    stmts: list[list[_Tok]] = []
    cur: list[_Tok] = []
    depth = 0
    for tok in toks:
        if tok.kind == "punct" and tok.value == "(":
            depth += 1
        elif tok.kind == "punct" and tok.value == ")":
            depth -= 1
            if depth < 0:
                raise SchemaValidationError("parse_error", f"unbalanced ')' at line {tok.line}")
        if tok.kind == "punct" and tok.value == ";" and depth == 0:
            if cur:
                stmts.append(cur)
            cur = []
            continue
        cur.append(tok)
    if depth != 0:
        raise SchemaValidationError("parse_error", "unbalanced parentheses")
    if cur:
        stmts.append(cur)
    return stmts


def _render_tokens(toks: Iterable[_Tok]) -> str:
    out: list[str] = []
    prev: _Tok | None = None
    before_prev: _Tok | None = None
    for tok in toks:
        unary = (
            prev is not None
            and prev.kind == "op"
            and prev.value in "+-"
            and (before_prev is None or before_prev.kind == "op" or (before_prev.kind == "punct" and before_prev.value in "(,"))
        )
        text = tok.value
        if tok.kind == "word":
            text = tok.value.upper() if tok.value.upper() in _SQL_KEYWORDS else tok.value
        elif tok.kind == "qident":
            text = quote_identifier(tok.value)
        if prev is not None:
            no_space = (
                (tok.kind == "punct" and tok.value in "),.[]")
                or (prev.kind == "punct" and prev.value in "(.[")
                or (tok.kind == "punct" and tok.value == "(" and prev.kind == "word")
                or (tok.kind == "op" and tok.value == "::")
                or (prev.kind == "op" and prev.value == "::")
                or unary
            )
            if not no_space:
                out.append(" ")
        out.append(text)
        before_prev = prev
        prev = tok
    return "".join(out)


_SQL_KEYWORDS = frozenset(
    "AND OR NOT NULL TRUE FALSE CURRENT_TIMESTAMP CURRENT_DATE CURRENT_TIME "
    "IN IS LIKE BETWEEN CASE WHEN THEN ELSE END".split()
)


class _Stream:
    def __init__(self, toks: list[_Tok]) -> None:
        self.toks = toks
        self.pos = 0

    def peek(self, offset: int = 0) -> _Tok | None:
        j = self.pos + offset
        return self.toks[j] if j < len(self.toks) else None

    def next(self) -> _Tok:
        tok = self.peek()
        if tok is None:
            raise SchemaValidationError("parse_error", "unexpected end of statement")
        self.pos += 1
        return tok

    def at_word(self, *words: str) -> bool:
        tok = self.peek()
        return tok is not None and tok.is_word(*words)

    def accept_word(self, *words: str) -> bool:
        if self.at_word(*words):
            self.pos += 1
            return True
        return False

    def expect_word(self, word: str) -> None:
        tok = self.next()
        if not tok.is_word(word):
            raise SchemaValidationError(
                "parse_error", f"expected {word} at line {tok.line}, found {tok.value!r}"
            )

    def at_punct(self, ch: str) -> bool:
        tok = self.peek()
        return tok is not None and tok.kind == "punct" and tok.value == ch

    def expect_punct(self, ch: str) -> None:
        tok = self.next()
        if not (tok.kind == "punct" and tok.value == ch):
            raise SchemaValidationError(
                "parse_error", f"expected {ch!r} at line {tok.line}, found {tok.value!r}"
            )

    def done(self) -> bool:
        return self.pos >= len(self.toks)

    def take_group(self) -> list[_Tok]:
        """Consume a parenthesized group and return its inner tokens."""
        self.expect_punct("(")
        depth = 1
        inner: list[_Tok] = []
        while True:
            tok = self.next()
            if tok.kind == "punct" and tok.value == "(":
                depth += 1
            elif tok.kind == "punct" and tok.value == ")":
                depth -= 1
                if depth == 0:
                    return inner
            inner.append(tok)


def _ident(tok: _Tok) -> str:
    if tok.kind == "qident":
        return tok.value
    if tok.kind == "word":
        return tok.value.lower()
    raise SchemaValidationError(
        "parse_error", f"expected identifier at line {tok.line}, found {tok.value!r}"
    )


def _qualified_name(stream: _Stream) -> str:
    name = _ident(stream.next())
    while stream.at_punct("."):
        stream.next()
        name = _ident(stream.next())  # schema qualifiers are dropped
    return name


def _split_commas(toks: list[_Tok]) -> list[list[_Tok]]:
    parts: list[list[_Tok]] = []
    cur: list[_Tok] = []
    depth = 0
    for tok in toks:
        if tok.kind == "punct" and tok.value == "(":
            depth += 1
        elif tok.kind == "punct" and tok.value == ")":
            depth -= 1
        if tok.kind == "punct" and tok.value == "," and depth == 0:
            parts.append(cur)
            cur = []
            continue
        cur.append(tok)
    parts.append(cur)
    return parts


def _ident_list(toks: list[_Tok]) -> tuple[str, ...]:
    names: list[str] = []
    for part in _split_commas(toks):
        if not part:
            raise SchemaValidationError("parse_error", "empty column list entry")
        # Allow "col ASC" / "col DESC" in index definitions.
        if len(part) > 1 and not all(t.is_word("ASC", "DESC") for t in part[1:]):
            raise SchemaValidationError(
                "parse_error",
                f"unsupported column list entry {_render_tokens(part)!r} at line {part[0].line}",
            )
        names.append(_ident(part[0]))
    return tuple(names)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

_COLUMN_STOP_WORDS = (
    "NOT",
    "NULL",
    "DEFAULT",
    "PRIMARY",
    "UNIQUE",
    "REFERENCES",
    "CHECK",
    "CONSTRAINT",
    "COLLATE",
    "GENERATED",
    "AUTOINCREMENT",
    "AUTO_INCREMENT",
    "IDENTITY",
)
_TABLE_CONSTRAINT_WORDS = ("CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK")


@dataclass
class _RawTable:
    name: str
    line: int
    columns: list[Column] = field(default_factory=list)
    constraints: list[Constraint] = field(default_factory=list)
    check_counter: int = 0


def parse_ddl(text: str) -> Schema:
    """Parse ``CREATE TABLE`` / ``CREATE INDEX`` DDL into a validated schema."""
    if not isinstance(text, str):
        raise TypeError("parse_ddl expects DDL text")
    tables: list[Table] = []
    indexes: list[Index] = []
    for stmt in _split_statements(_tokenize(text)):
        stream = _Stream(stmt)
        first = stream.peek()
        assert first is not None
        if not first.is_word("CREATE"):
            raise SchemaValidationError(
                "parse_error",
                f"unsupported statement at line {first.line}: only CREATE TABLE/INDEX is accepted",
            )
        stream.next()
        unique = stream.accept_word("UNIQUE")
        if stream.accept_word("INDEX"):
            indexes.append(_parse_index(stream, unique))
            continue
        if unique:
            raise SchemaValidationError("parse_error", f"expected INDEX at line {first.line}")
        stream.accept_word("TEMPORARY", "TEMP")
        if stream.accept_word("TABLE"):
            tables.append(_parse_table(stream, first.line))
            continue
        raise SchemaValidationError(
            "parse_error", f"unsupported CREATE statement at line {first.line}"
        )
    return build_schema(tables, indexes)


def _skip_if_not_exists(stream: _Stream) -> None:
    if stream.at_word("IF"):
        stream.next()
        stream.expect_word("NOT")
        stream.expect_word("EXISTS")


def _parse_index(stream: _Stream, unique: bool) -> Index:
    stream.accept_word("CONCURRENTLY")
    _skip_if_not_exists(stream)
    name = _qualified_name(stream)
    stream.expect_word("ON")
    table = _qualified_name(stream)
    if stream.accept_word("USING"):
        stream.next()
    columns = _ident_list(stream.take_group())
    if not stream.done():
        tok = stream.peek()
        assert tok is not None
        raise SchemaValidationError(
            "parse_error", f"unsupported index clause at line {tok.line}: {tok.value!r}"
        )
    return Index(name=name, table=table, columns=columns, unique=unique)


def _parse_table(stream: _Stream, line: int) -> Table:
    _skip_if_not_exists(stream)
    raw = _RawTable(name=_qualified_name(stream), line=line)
    body = stream.take_group()
    for part in _split_commas(body):
        if not part:
            raise SchemaValidationError(
                "parse_error", f"empty definition in table {raw.name!r}", raw.name
            )
        if part[0].kind == "word" and part[0].value.upper() in _TABLE_CONSTRAINT_WORDS:
            _parse_table_constraint(raw, _Stream(part))
        else:
            _parse_column(raw, _Stream(part))
    if not raw.columns:
        raise SchemaValidationError("empty_table", f"table {raw.name!r} has no columns", raw.name)
    pk_cols = set()
    for con in raw.constraints:
        if con.kind == PRIMARY_KEY:
            pk_cols.update(con.columns)
    columns = [
        Column(c.name, c.type, nullable=False, default=c.default) if c.name in pk_cols else c
        for c in raw.columns
    ]
    return Table(name=raw.name, columns=tuple(columns), constraints=tuple(raw.constraints))


def _auto_name(prefix: str, table: str, columns: tuple[str, ...]) -> str:
    return "_".join((prefix, table) + tuple(columns))


def _parse_references(stream: _Stream) -> tuple[str, tuple[str, ...]]:
    stream.expect_word("REFERENCES")
    ref_table = _qualified_name(stream)
    ref_cols: tuple[str, ...] = ()
    if stream.at_punct("("):
        ref_cols = _ident_list(stream.take_group())
    # Skip referential actions / match clauses.
    while stream.at_word("ON", "MATCH", "DEFERRABLE", "INITIALLY", "NOT"):
        if stream.at_word("NOT"):
            nxt = stream.peek(1)
            if nxt is None or not nxt.is_word("DEFERRABLE"):
                break
            stream.next()
            stream.next()
            continue
        word = stream.next().value.upper()
        if word == "ON":
            stream.next()  # DELETE / UPDATE
            action = stream.next()
            if action.is_word("SET", "NO"):
                stream.next()
        else:
            stream.next()
    return ref_table, ref_cols


def _parse_table_constraint(raw: _RawTable, stream: _Stream) -> None:
    name: str | None = None
    if stream.accept_word("CONSTRAINT"):
        name = _ident(stream.next())
    tok = stream.next()
    if tok.is_word("PRIMARY"):
        stream.expect_word("KEY")
        cols = _ident_list(stream.take_group())
        con = Constraint(name or f"pk_{raw.name}", PRIMARY_KEY, cols)
    elif tok.is_word("UNIQUE"):
        stream.accept_word("KEY")
        cols = _ident_list(stream.take_group())
        con = Constraint(name or _auto_name("uq", raw.name, cols), UNIQUE, cols)
    elif tok.is_word("FOREIGN"):
        stream.expect_word("KEY")
        cols = _ident_list(stream.take_group())
        ref_table, ref_cols = _parse_references(stream)
        con = Constraint(
            name or _auto_name("fk", raw.name, cols), FOREIGN_KEY, cols, ref_table, ref_cols
        )
    elif tok.is_word("CHECK"):
        expr = _render_tokens(stream.take_group())
        raw.check_counter += 1
        con = Constraint(
            name or f"ck_{raw.name}_{raw.check_counter}", CHECK, (), expression=expr
        )
    else:
        raise SchemaValidationError(
            "parse_error", f"unsupported table constraint at line {tok.line}", raw.name
        )
    if not stream.done():
        extra = stream.peek()
        assert extra is not None
        raise SchemaValidationError(
            "parse_error",
            f"unexpected {extra.value!r} after constraint at line {extra.line}",
            raw.name,
        )
    raw.constraints.append(con)


def _parse_column(raw: _RawTable, stream: _Stream) -> None:
    name_tok = stream.next()
    name = _ident(name_tok)
    type_toks: list[_Tok] = []
    while not stream.done() and not stream.at_word(*_COLUMN_STOP_WORDS):
        if stream.at_punct("("):
            group = stream.take_group()
            type_toks.append(_Tok("punct", "(", name_tok.line))
            type_toks.extend(group)
            type_toks.append(_Tok("punct", ")", name_tok.line))
        else:
            type_toks.append(stream.next())
    if not type_toks:
        raise SchemaValidationError(
            "parse_error",
            f"column {raw.name}.{name} has no type (line {name_tok.line})",
            f"{raw.name}.{name}",
        )
    col_type = normalize_type(" ".join(_type_text(t) for t in type_toks))
    nullable = True
    default: str | None = None
    while not stream.done():
        cname: str | None = None
        if stream.accept_word("CONSTRAINT"):
            cname = _ident(stream.next())
        tok = stream.next()
        if tok.is_word("NOT"):
            stream.expect_word("NULL")
            nullable = False
        elif tok.is_word("NULL"):
            nullable = True
        elif tok.is_word("DEFAULT"):
            default = _parse_default(stream)
        elif tok.is_word("PRIMARY"):
            stream.expect_word("KEY")
            stream.accept_word("ASC", "DESC")
            raw.constraints.append(Constraint(cname or f"pk_{raw.name}", PRIMARY_KEY, (name,)))
            nullable = False
        elif tok.is_word("UNIQUE"):
            raw.constraints.append(
                Constraint(cname or _auto_name("uq", raw.name, (name,)), UNIQUE, (name,))
            )
        elif tok.is_word("REFERENCES"):
            stream.pos -= 1
            ref_table, ref_cols = _parse_references(stream)
            raw.constraints.append(
                Constraint(
                    cname or _auto_name("fk", raw.name, (name,)),
                    FOREIGN_KEY,
                    (name,),
                    ref_table,
                    ref_cols,
                )
            )
        elif tok.is_word("CHECK"):
            expr = _render_tokens(stream.take_group())
            raw.check_counter += 1
            raw.constraints.append(
                Constraint(cname or f"ck_{raw.name}_{raw.check_counter}", CHECK, (), expression=expr)
            )
        elif tok.is_word("COLLATE"):
            stream.next()
        elif tok.is_word("AUTOINCREMENT", "AUTO_INCREMENT"):
            pass
        else:
            raise SchemaValidationError(
                "parse_error",
                f"unsupported column clause {tok.value!r} for {raw.name}.{name} at line {tok.line}",
                f"{raw.name}.{name}",
            )
    raw.columns.append(Column(name, col_type, nullable=nullable, default=default))


def _type_text(tok: _Tok) -> str:
    if tok.kind == "qident":
        return tok.value
    return tok.value


def _parse_default(stream: _Stream) -> str:
    toks: list[_Tok] = []
    if stream.at_punct("("):
        group = stream.take_group()
        return "(" + _render_tokens(group) + ")"
    while not stream.done() and not stream.at_word(*(w for w in _COLUMN_STOP_WORDS if w != "NULL")):
        if stream.at_word("NULL") and toks:
            break
        if stream.at_punct("("):
            group = stream.take_group()
            toks.append(_Tok("punct", "(", 0))
            toks.extend(group)
            toks.append(_Tok("punct", ")", 0))
        else:
            toks.append(stream.next())
    if not toks:
        raise SchemaValidationError("parse_error", "DEFAULT without an expression")
    return _render_tokens(toks)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def build_schema(tables: Iterable[Table], indexes: Iterable[Index] = ()) -> Schema:
    """Validate the given tables and indexes, then return a :class:`Schema`."""
    tables = list(tables)
    indexes = list(indexes)
    _validate_parts(tables, indexes)
    return Schema(tables=tuple(tables), indexes=tuple(indexes))


def validate_schema(schema: Schema) -> Schema:
    """Raise :class:`SchemaValidationError` if ``schema`` is inconsistent."""
    _validate_parts(list(schema.tables), list(schema.indexes))
    return schema


def _validate_parts(tables: list[Table], indexes: list[Index]) -> None:
    by_name: dict[str, Table] = {}
    for table in tables:
        if table.name in by_name:
            raise SchemaValidationError(
                "duplicate_table", f"table {table.name!r} is defined more than once", table.name
            )
        by_name[table.name] = table
    constraint_names: set[str] = set()
    for table in sorted(tables, key=lambda t: t.name):
        if not table.columns:
            raise SchemaValidationError(
                "empty_table", f"table {table.name!r} has no columns", table.name
            )
        seen: set[str] = set()
        for col in table.columns:
            if col.name in seen:
                raise SchemaValidationError(
                    "duplicate_column",
                    f"column {col.name!r} is defined more than once in table {table.name!r}",
                    f"{table.name}.{col.name}",
                )
            seen.add(col.name)
        pk_count = sum(1 for c in table.constraints if c.kind == PRIMARY_KEY)
        if pk_count > 1:
            raise SchemaValidationError(
                "multiple_primary_keys",
                f"table {table.name!r} declares more than one primary key",
                table.name,
            )
        for con in table.constraints:
            if con.name in constraint_names:
                raise SchemaValidationError(
                    "duplicate_constraint",
                    f"constraint {con.name!r} is defined more than once",
                    con.name,
                )
            constraint_names.add(con.name)
            if con.kind != CHECK and not con.columns:
                raise SchemaValidationError(
                    "parse_error", f"constraint {con.name!r} has no columns", con.name
                )
            for col in con.columns:
                if col not in seen:
                    raise SchemaValidationError(
                        "unknown_column",
                        f"constraint {con.name!r} names unknown column {table.name}.{col}",
                        f"{table.name}.{col}",
                    )
            if con.kind == FOREIGN_KEY:
                _validate_foreign_key(table, con, by_name)
    index_names: set[str] = set()
    for idx in sorted(indexes, key=lambda i: (i.table, i.name)):
        if idx.name in index_names:
            raise SchemaValidationError(
                "duplicate_index", f"index {idx.name!r} is defined more than once", idx.name
            )
        index_names.add(idx.name)
        target = by_name.get(idx.table)
        if target is None:
            raise SchemaValidationError(
                "unknown_table",
                f"index {idx.name!r} is defined on unknown table {idx.table!r}",
                idx.name,
            )
        if not idx.columns:
            raise SchemaValidationError("parse_error", f"index {idx.name!r} has no columns", idx.name)
        if len(set(idx.columns)) != len(idx.columns):
            raise SchemaValidationError(
                "duplicate_column", f"index {idx.name!r} repeats a column", idx.name
            )
        for col in idx.columns:
            if target.column(col) is None:
                raise SchemaValidationError(
                    "unknown_column",
                    f"index {idx.name!r} names unknown column {idx.table}.{col}",
                    f"{idx.table}.{col}",
                )


def _validate_foreign_key(table: Table, con: Constraint, by_name: dict[str, Table]) -> None:
    target = by_name.get(con.ref_table or "")
    if target is None:
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"foreign key {con.name!r} on {table.name!r} references unknown table {con.ref_table!r}",
            con.name,
        )
    ref_cols = con.ref_columns or target.primary_key
    if not ref_cols:
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"foreign key {con.name!r} references {target.name!r}, which has no primary key",
            con.name,
        )
    if len(ref_cols) != len(con.columns):
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"foreign key {con.name!r} has {len(con.columns)} column(s) but references {len(ref_cols)}",
            con.name,
        )
    for col in ref_cols:
        if target.column(col) is None:
            raise SchemaValidationError(
                "invalid_foreign_key",
                f"foreign key {con.name!r} references unknown column {target.name}.{col}",
                con.name,
            )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

_PLAIN_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")
_RESERVED = frozenset(
    "all and as asc by check column constraint create default delete desc distinct "
    "drop foreign from grant group having in index insert into is key limit not null "
    "on or order primary references select table to union unique update user using "
    "values where with".split()
)


def quote_identifier(name: str) -> str:
    """Return ``name`` as SQL, double-quoting it only when required."""
    if _PLAIN_IDENT.match(name) and name not in _RESERVED:
        return name
    return '"' + name.replace('"', '""') + '"'


def _cols(cols: Iterable[str]) -> str:
    return ", ".join(quote_identifier(c) for c in cols)


def render_column(col: Column) -> str:
    parts = [quote_identifier(col.name), col.type]
    if col.default is not None:
        parts.append(f"DEFAULT {col.default}")
    if not col.nullable:
        parts.append("NOT NULL")
    return " ".join(parts)


def render_constraint(con: Constraint) -> str:
    head = f"CONSTRAINT {quote_identifier(con.name)} "
    if con.kind == PRIMARY_KEY:
        return head + f"PRIMARY KEY ({_cols(con.columns)})"
    if con.kind == UNIQUE:
        return head + f"UNIQUE ({_cols(con.columns)})"
    if con.kind == FOREIGN_KEY:
        ref = f"REFERENCES {quote_identifier(con.ref_table or '')}"
        if con.ref_columns:
            ref += f" ({_cols(con.ref_columns)})"
        return head + f"FOREIGN KEY ({_cols(con.columns)}) {ref}"
    return head + f"CHECK ({con.expression})"


def render_create_table(table: Table, *, include_foreign_keys: bool = True) -> str:
    items = [render_column(c) for c in table.columns]
    items.extend(
        render_constraint(c)
        for c in table.constraints
        if include_foreign_keys or c.kind != FOREIGN_KEY
    )
    body = ",\n  ".join(items)
    return f"CREATE TABLE {quote_identifier(table.name)} (\n  {body}\n);"


def render_create_index(idx: Index) -> str:
    unique = "UNIQUE " if idx.unique else ""
    return (
        f"CREATE {unique}INDEX {quote_identifier(idx.name)} "
        f"ON {quote_identifier(idx.table)} ({_cols(idx.columns)});"
    )
