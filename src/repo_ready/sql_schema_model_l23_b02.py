"""Parse PostgreSQL/ANSI-style DDL into a normalized, validated schema model.

Pure standard library. :func:`parse_schema` accepts SQL text and returns a
:class:`Schema` made of :class:`Table` objects (columns, primary key, foreign
keys, unique constraints, checks) and :class:`Index` objects created with
``CREATE [UNIQUE] INDEX``.

Supported statements are ``CREATE TABLE [IF NOT EXISTS]`` and
``CREATE [UNIQUE] INDEX [IF NOT EXISTS] ... ON [ONLY] table (cols)``.  Any other
statement raises :class:`SchemaValidationError` with code
``unsupported_statement`` (fail closed).

Normalization: unquoted and quoted identifiers (``"x"``, ```x```, ``[x]``) are
lower-cased and unquoted so ``Users`` and ``"users"`` are the same name; column
types are upper-cased with whitespace collapsed; comments are ignored.

Validation (:func:`validate_schema`) fails closed with :class:`SchemaValidationError`
whose ``code`` is one of :data:`ERROR_CODES`:

``duplicate_table``, ``duplicate_column``, ``duplicate_index`` -- a name is used twice;
``invalid_foreign_key`` -- a foreign key references an unknown table or column, or
its column lists are empty or of different lengths;
``invalid_index`` -- an index names an unknown table or column;
``invalid_constraint`` -- a primary key or unique constraint names an unknown column;
``unsupported_statement``, ``syntax_error`` -- the SQL text cannot be parsed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ERROR_CODES",
    "Column",
    "ForeignKey",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "parse_schema",
    "validate_schema",
]

ERROR_CODES: tuple[str, ...] = (
    "duplicate_table",
    "duplicate_column",
    "duplicate_index",
    "invalid_foreign_key",
    "invalid_index",
    "invalid_constraint",
    "unsupported_statement",
    "syntax_error",
)


class SchemaValidationError(ValueError):
    """Typed error raised for malformed or inconsistent schema input."""

    def __init__(self, code: str, message: str) -> None:
        if code not in ERROR_CODES:
            raise ValueError(f"unknown schema error code: {code!r}")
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
class ForeignKey:
    columns: tuple[str, ...]
    ref_table: str
    ref_columns: tuple[str, ...]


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
    primary_key: tuple[str, ...] = ()
    foreign_keys: tuple[ForeignKey, ...] = ()
    unique_constraints: tuple[tuple[str, ...], ...] = ()
    checks: tuple[str, ...] = ()

    def column(self, name: str) -> Column | None:
        for col in self.columns:
            if col.name == name:
                return col
        return None


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        for tbl in self.tables:
            if tbl.name == name:
                return tbl
        return None

    def index_map(self) -> dict[str, Index]:
        return {idx.name: idx for idx in self.indexes}


# ---------------------------------------------------------------------------
# Lexing helpers
# ---------------------------------------------------------------------------

_IDENT = r'(?:"[^"]+"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][A-Za-z0-9_$]*)'
_IDENT_RE = re.compile(rf"\s*({_IDENT})\s*")
_QUOTE_CHARS = "'\"`"


def _norm_ident(token: str) -> str:
    token = token.strip()
    if len(token) >= 2 and (
        (token[0] == '"' and token[-1] == '"')
        or (token[0] == "`" and token[-1] == "`")
        or (token[0] == "[" and token[-1] == "]")
    ):
        token = token[1:-1]
    return token.strip().lower()


def _ident_list(text: str, where: str) -> tuple[str, ...]:
    """Parse ``a, "b", c`` into normalized names; each item may carry ASC/DESC."""
    names: list[str] = []
    for item in _split_top_level(text, ","):
        m = _IDENT_RE.match(item)
        if not m or item[m.end():].strip().upper() not in ("", "ASC", "DESC"):
            raise SchemaValidationError("syntax_error", f"bad column list in {where}: {text.strip()!r}")
        names.append(_norm_ident(m.group(1)))
    if not names:
        raise SchemaValidationError("syntax_error", f"empty column list in {where}")
    return tuple(names)


def _strip_comments(sql: str) -> str:
    out: list[str] = []
    i, n, quote = 0, len(sql), None
    while i < n:
        c = sql[i]
        if quote:
            out.append(c)
            if c == quote:
                quote = None
            i += 1
            continue
        if c in _QUOTE_CHARS:
            quote = c
            out.append(c)
            i += 1
            continue
        if sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j == -1 else j
            continue
        if sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            if j == -1:
                raise SchemaValidationError("syntax_error", "unterminated block comment")
            out.append(" ")
            i = j + 2
            continue
        out.append(c)
        i += 1
    if quote:
        raise SchemaValidationError("syntax_error", "unterminated quoted text")
    return "".join(out)


def _split_statements(sql: str) -> list[str]:
    statements: list[str] = []
    buf: list[str] = []
    depth, quote = 0, None
    for c in sql:
        if quote:
            buf.append(c)
            if c == quote:
                quote = None
            continue
        if c in _QUOTE_CHARS:
            quote = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth < 0:
                raise SchemaValidationError("syntax_error", "unbalanced parenthesis")
        elif c == ";" and depth == 0:
            text = "".join(buf).strip()
            if text:
                statements.append(text)
            buf = []
            continue
        buf.append(c)
    if depth != 0:
        raise SchemaValidationError("syntax_error", "unbalanced parenthesis")
    text = "".join(buf).strip()
    if text:
        statements.append(text)
    return statements


def _split_top_level(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth, quote = 0, None
    for c in text:
        if quote:
            buf.append(c)
            if c == quote:
                quote = None
            continue
        if c in _QUOTE_CHARS:
            quote = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
            continue
        buf.append(c)
    last = "".join(buf).strip()
    if last or parts:
        parts.append(last)
    return [p for p in parts if p]


# ---------------------------------------------------------------------------
# Statement parsing
# ---------------------------------------------------------------------------

_CREATE_TABLE_RE = re.compile(
    rf"^CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s*\((.*)\)\s*$",
    re.IGNORECASE | re.DOTALL,
)
_CREATE_INDEX_RE = re.compile(
    rf"^CREATE\s+(UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})"
    rf"\s+ON\s+(?:ONLY\s+)?({_IDENT})\s*(?:USING\s+\w+\s*)?\((.*)\)\s*$",
    re.IGNORECASE | re.DOTALL,
)
_CONSTRAINT_START_RE = re.compile(r"^(CONSTRAINT|PRIMARY\s+KEY|FOREIGN\s+KEY|UNIQUE|CHECK)\b", re.IGNORECASE)
_COLUMN_STOP_WORDS = {
    "NOT", "NULL", "DEFAULT", "PRIMARY", "REFERENCES", "UNIQUE", "CHECK", "CONSTRAINT",
    "COLLATE", "GENERATED", "AUTO_INCREMENT",
}


def _parse_column(item: str, table: str) -> Column:
    m = _IDENT_RE.match(item)
    if not m:
        raise SchemaValidationError("syntax_error", f"bad column definition in {table}: {item!r}")
    name = _norm_ident(m.group(1))
    rest = item[m.end():].strip()
    tokens = re.findall(r"[^\s(]+(?:\([^()]*\))?|\([^()]*\)", rest)
    type_tokens: list[str] = []
    for tok in tokens:
        if tok.upper().rstrip(",") in _COLUMN_STOP_WORDS:
            break
        type_tokens.append(tok)
    if not type_tokens:
        raise SchemaValidationError("syntax_error", f"column {name!r} in {table} has no type")
    col_type = re.sub(r"\s+", " ", " ".join(type_tokens)).upper()
    upper_rest = " " + re.sub(r"\s+", " ", rest.upper()) + " "
    nullable = not re.search(r"\sNOT NULL\s|\sPRIMARY KEY\s", upper_rest)
    default = None
    dm = re.search(r"\sDEFAULT\s+(.+?)(?=\s(?:NOT\s+NULL|NULL|PRIMARY|REFERENCES|UNIQUE|CHECK|CONSTRAINT)\b|$)",
                   rest, re.IGNORECASE)
    if dm:
        default = re.sub(r"\s+", " ", dm.group(1).strip())
    return Column(name=name, type=col_type, nullable=nullable, default=default)


def _parse_table_constraint(item: str, table: str, columns: list[Column],
                            pk: list[tuple[str, ...]], fks: list[ForeignKey],
                            uniques: list[tuple[str, ...]], checks: list[str]) -> None:
    body = re.sub(r"^CONSTRAINT\s+" + _IDENT + r"\s+", "", item, flags=re.IGNORECASE)
    upper = body.upper()
    if upper.startswith("PRIMARY KEY"):
        m = re.match(r"PRIMARY\s+KEY\s*\((.*)\)", body, re.IGNORECASE | re.DOTALL)
        if not m:
            raise SchemaValidationError("syntax_error", f"bad primary key in {table}")
        pk.append(_ident_list(m.group(1), f"primary key of {table}"))
    elif upper.startswith("UNIQUE"):
        m = re.match(r"UNIQUE\s*\((.*)\)", body, re.IGNORECASE | re.DOTALL)
        if not m:
            raise SchemaValidationError("syntax_error", f"bad unique constraint in {table}")
        uniques.append(_ident_list(m.group(1), f"unique constraint of {table}"))
    elif upper.startswith("FOREIGN KEY"):
        m = re.match(
            rf"FOREIGN\s+KEY\s*\((.*?)\)\s*REFERENCES\s+({_IDENT})\s*(?:\((.*?)\))?",
            body, re.IGNORECASE | re.DOTALL,
        )
        if not m:
            raise SchemaValidationError("syntax_error", f"bad foreign key in {table}")
        cols = _ident_list(m.group(1), f"foreign key of {table}")
        ref_table = _norm_ident(m.group(2))
        ref_cols = _ident_list(m.group(3), f"foreign key of {table}") if m.group(3) else ()
        fks.append(ForeignKey(columns=cols, ref_table=ref_table, ref_columns=ref_cols))
    elif upper.startswith("CHECK"):
        checks.append(re.sub(r"\s+", " ", body[5:].strip()))
    else:
        raise SchemaValidationError("syntax_error", f"unsupported table element in {table}: {item!r}")


def _parse_create_table(name_token: str, body: str) -> Table:
    table = _norm_ident(name_token)
    columns: list[Column] = []
    pk: list[tuple[str, ...]] = []
    fks: list[ForeignKey] = []
    uniques: list[tuple[str, ...]] = []
    checks: list[str] = []
    items = _split_top_level(body, ",")
    if not items:
        raise SchemaValidationError("syntax_error", f"table {table} has no definitions")
    for item in items:
        if _CONSTRAINT_START_RE.match(item):
            _parse_table_constraint(item, table, columns, pk, fks, uniques, checks)
        else:
            col = _parse_column(item, table)
            columns.append(col)
    # Column-level PRIMARY KEY / UNIQUE / REFERENCES clauses.
    for item in items:
        if _CONSTRAINT_START_RE.match(item):
            continue
        col_name = _norm_ident(_IDENT_RE.match(item).group(1))
        upper = " " + re.sub(r"\s+", " ", item.upper()) + " "
        if " PRIMARY KEY " in upper:
            pk.append((col_name,))
        if " UNIQUE " in upper:
            uniques.append((col_name,))
        rm = re.search(rf"REFERENCES\s+({_IDENT})\s*(?:\((.*?)\))?", item, re.IGNORECASE)
        if rm:
            ref_cols = _ident_list(rm.group(2), f"foreign key of {table}") if rm.group(2) else ()
            fks.append(ForeignKey(columns=(col_name,), ref_table=_norm_ident(rm.group(1)),
                                  ref_columns=ref_cols))
    if not columns:
        raise SchemaValidationError("syntax_error", f"table {table} has no columns")
    if len(pk) > 1:
        raise SchemaValidationError("invalid_constraint", f"table {table} declares more than one primary key")
    return Table(
        name=table,
        columns=tuple(columns),
        primary_key=pk[0] if pk else (),
        foreign_keys=tuple(fks),
        unique_constraints=tuple(uniques),
        checks=tuple(checks),
    )


def _parse_statement(stmt: str) -> tuple[str, object]:
    head = stmt.split(None, 1)[0].upper() if stmt.split() else ""
    if head != "CREATE":
        raise SchemaValidationError("unsupported_statement", f"only CREATE statements are supported: {stmt[:60]!r}")
    m = _CREATE_TABLE_RE.match(stmt)
    if m:
        return "table", _parse_create_table(m.group(1), m.group(2))
    m = _CREATE_INDEX_RE.match(stmt)
    if m:
        index = Index(
            name=_norm_ident(m.group(2)),
            table=_norm_ident(m.group(3)),
            columns=_ident_list(m.group(4), f"index {_norm_ident(m.group(2))}"),
            unique=bool(m.group(1)),
        )
        return "index", index
    raise SchemaValidationError("unsupported_statement", f"unsupported CREATE statement: {stmt[:60]!r}")


def validate_schema(schema: Schema) -> Schema:
    """Fail closed on duplicate names and dangling references; returns ``schema``."""
    if not isinstance(schema, Schema):
        raise TypeError("validate_schema expects a Schema")
    seen_tables: set[str] = set()
    for tbl in schema.tables:
        if tbl.name in seen_tables:
            raise SchemaValidationError("duplicate_table", f"table {tbl.name!r} is defined more than once")
        seen_tables.add(tbl.name)
    by_name = {t.name: t for t in schema.tables}
    for tbl in schema.tables:
        seen_cols: set[str] = set()
        for col in tbl.columns:
            if col.name in seen_cols:
                raise SchemaValidationError("duplicate_column", f"column {col.name!r} repeated in {tbl.name!r}")
            seen_cols.add(col.name)
        for key in (tbl.primary_key, *tbl.unique_constraints):
            for c in key:
                if c not in seen_cols:
                    raise SchemaValidationError("invalid_constraint",
                                                f"constraint on unknown column {c!r} in {tbl.name!r}")
        for fk in tbl.foreign_keys:
            if not fk.columns or any(c not in seen_cols for c in fk.columns):
                raise SchemaValidationError("invalid_foreign_key",
                                            f"foreign key in {tbl.name!r} uses unknown columns")
            target = by_name.get(fk.ref_table)
            if target is None:
                raise SchemaValidationError("invalid_foreign_key",
                                            f"foreign key in {tbl.name!r} references unknown table {fk.ref_table!r}")
            ref_cols = fk.ref_columns or target.primary_key
            if not ref_cols:
                raise SchemaValidationError("invalid_foreign_key",
                                            f"foreign key in {tbl.name!r} has no referenced columns")
            if len(ref_cols) != len(fk.columns):
                raise SchemaValidationError("invalid_foreign_key",
                                            f"foreign key in {tbl.name!r} has mismatched column counts")
            for rc in ref_cols:
                if target.column(rc) is None:
                    raise SchemaValidationError("invalid_foreign_key",
                                                f"foreign key references unknown column {rc!r} of {fk.ref_table!r}")
    seen_idx: set[str] = set()
    for idx in schema.indexes:
        if idx.name in seen_idx:
            raise SchemaValidationError("duplicate_index", f"index {idx.name!r} is defined more than once")
        seen_idx.add(idx.name)
        tbl = by_name.get(idx.table)
        if tbl is None:
            raise SchemaValidationError("invalid_index", f"index {idx.name!r} is on unknown table {idx.table!r}")
        for c in idx.columns:
            if tbl.column(c) is None:
                raise SchemaValidationError("invalid_index", f"index {idx.name!r} uses unknown column {c!r}")
    return schema


def parse_schema(sql: str) -> Schema:
    """Parse DDL text into a validated :class:`Schema`.

    Raises :class:`TypeError` for non-string input and
    :class:`SchemaValidationError` for malformed or inconsistent DDL.
    """
    if not isinstance(sql, str):
        raise TypeError("parse_schema expects str")
    tables: list[Table] = []
    indexes: list[Index] = []
    for stmt in _split_statements(_strip_comments(sql)):
        kind, obj = _parse_statement(stmt)
        if kind == "table":
            tables.append(obj)  # type: ignore[arg-type]
        else:
            indexes.append(obj)  # type: ignore[arg-type]
    # Duplicate detection is done on the raw parse so the error is typed.
    return validate_schema(Schema(tables=tuple(tables), indexes=tuple(indexes)))
