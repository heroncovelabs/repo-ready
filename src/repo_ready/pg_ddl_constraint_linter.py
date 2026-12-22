"""Statically lint PostgreSQL DDL files for constraint and index hazards.

The files are read as one schema history and checked by these rules:

- ``missing_not_null`` (warning): a column that can hold ``NULL`` without
  saying so. ``NOT NULL``, an explicit ``NULL``, a primary key, a serial type
  or an identity clause all count as a decision, whether made in the column
  definition or by a later ``ALTER TABLE``;
- ``unsafe_btree_key``: a B-tree index, primary key or unique constraint whose
  worst-case key exceeds 2704 bytes (error), or that includes a column with no
  length bound (warning);
- ``volatile_index_expression`` (error): an index expression or predicate that
  uses a function which is not ``IMMUTABLE``, either a well-known built-in or
  one declared in the linted files.

Key sizes assume 4 bytes per character plus a 4 byte variable-length header.
Types and expressions whose size cannot be determined statically are not
counted. Renames are not tracked, and built-ins whose volatility depends on
argument types (such as ``date_trunc``) are not reported.

The linter only reads the text it is given, so it behaves the same for a
public repo and a private repo. Only the Python standard library is used and
results are fully deterministic.

Maintained by The Ormas team.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

__all__ = ["BTREE_KEY_LIMIT", "RULES", "DdlLintFinding", "lint_ddl", "lint_ddl_files"]

BTREE_KEY_LIMIT = 2704

ERROR = "error"
WARNING = "warning"

# Rule identifiers in the order findings on the same line are reported.
RULES = ("missing_not_null", "unsafe_btree_key", "volatile_index_expression")

_LEXEME = re.compile(
    r"""
    (?P<space>\s+)
    |(?P<line_comment>--[^\n]*)
    |(?P<block_comment>/\*)
    |(?P<estring>[eE]'(?:\\.|''|[^'\\])*(?:'|\Z))
    |(?P<string>'(?:''|[^'])*(?:'|\Z))
    |(?P<quoted>"(?:""|[^"])*(?:"|\Z))
    |(?P<dollar>\$(?:[^\W\d]\w*)?\$)
    |(?P<number>\d+(?:\.\d+)?)
    |(?P<word>[^\W\d][\w$]*)
    |(?P<punct>::|.)
    """,
    re.VERBOSE | re.DOTALL,
)
_COMMENT_MARK = re.compile(r"/\*|\*/")

_FIXED_SIZES = {
    "bool": 1,
    "boolean": 1,
    "smallint": 2,
    "int2": 2,
    "smallserial": 2,
    "serial2": 2,
    "int": 4,
    "integer": 4,
    "int4": 4,
    "serial": 4,
    "serial4": 4,
    "bigint": 8,
    "int8": 8,
    "bigserial": 8,
    "serial8": 8,
    "real": 4,
    "float4": 4,
    "float": 8,
    "float8": 8,
    "double precision": 8,
    "money": 8,
    "oid": 4,
    "date": 4,
    "time": 8,
    "timetz": 12,
    "timestamp": 8,
    "timestamptz": 8,
    "interval": 16,
    "uuid": 16,
    "inet": 22,
    "cidr": 22,
    "macaddr": 6,
    "macaddr8": 8,
    "name": 64,
    "point": 16,
}
_SERIAL_TYPES = frozenset({"smallserial", "serial2", "serial", "serial4", "bigserial", "serial8"})
_CHARACTER_TYPES = frozenset({"char", "character", "bpchar", "varchar", "character varying"})
_UNBOUNDED_TYPES = frozenset({"text", "citext", "bytea", "json", "jsonb", "xml", "tsvector"})

# Built-in functions that are STABLE or VOLATILE, so PostgreSQL rejects them in indexes.
_MUTABLE_FUNCTIONS = frozenset(
    """
    clock_timestamp currval current_setting gen_random_bytes gen_random_uuid lastval nextval now
    pg_backend_pid random set_config setval statement_timestamp timeofday transaction_timestamp
    txid_current uuid_generate_v1 uuid_generate_v1mc uuid_generate_v4 uuidv4 uuidv7
    """.split()
)
# SQL keywords that behave as such functions but take no parentheses.
_MUTABLE_KEYWORDS = frozenset(
    """
    current_catalog current_date current_role current_schema current_time current_timestamp
    current_user localtime localtimestamp session_user
    """.split()
)

_COLUMN_CLAUSES = frozenset(
    "check collate compression constraint default deferrable generated not null primary "
    "references storage unique".split()
)
_TABLE_CONSTRAINTS = frozenset("check constraint exclude foreign primary unique".split())


@dataclass(frozen=True)
class DdlLintFinding:
    """One hazard found in a DDL file: ``line`` is 1-based."""

    file: str
    line: int
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class _Token:
    kind: str  # "word", "quoted", "string", "number" or "punct"
    value: str  # words are lower-cased, quoted identifiers unquoted, strings blanked
    line: int

    def is_(self, *values: str) -> bool:
        return self.kind in ("word", "punct") and self.value in values

    @property
    def is_name(self) -> bool:
        return self.kind in ("word", "quoted")


@dataclass
class _Column:
    file: str
    line: int
    type_name: str
    type_args: tuple[int, ...]
    is_array: bool
    decided: bool  # nullability has been stated or implied


@dataclass(frozen=True)
class _Index:
    file: str
    line: int
    label: str
    name: str
    table: str
    keys: tuple[tuple[str, str, int], ...]  # (kind, column, length)


@dataclass
class _Schema:
    findings: list[DdlLintFinding] = field(default_factory=list)
    tables: set[str] = field(default_factory=set)
    columns: dict[tuple[str, str], _Column] = field(default_factory=dict)
    indexes: list[_Index] = field(default_factory=list)
    mutable_functions: set[str] = field(default_factory=set)

    def report(self, file: str, line: int, rule: str, severity: str, message: str) -> None:
        self.findings.append(DdlLintFinding(file, line, rule, severity, message))

    def set_decided(self, table: str, names: list[str], decided: bool = True) -> None:
        for name in names:
            if column := self.columns.get((table, name)):
                column.decided = decided


def _comment_end(text: str, start: int) -> int:
    """Return the index past the (possibly nested) block comment opened at ``start``."""
    depth = 0
    for mark in _COMMENT_MARK.finditer(text, start):
        depth += 1 if mark.group() == "/*" else -1
        if depth == 0:
            return mark.end()
    return len(text)


def _statements(sql_text: str) -> list[list[_Token]]:
    """Tokenise ``sql_text`` without comments and split it on semicolons."""
    statements: list[list[_Token]] = [[]]
    position = 0
    line = 1
    while position < len(sql_text):
        match = _LEXEME.match(sql_text, position)
        kind, value, end = match.lastgroup, match.group(), match.end()
        if kind == "block_comment":
            end = _comment_end(sql_text, position)
        elif kind == "dollar":
            close = sql_text.find(value, end)
            end = len(sql_text) if close == -1 else close + len(value)
            statements[-1].append(_Token("string", "", line))
        elif kind in ("string", "estring"):
            statements[-1].append(_Token("string", "", line))
        elif kind == "quoted":
            statements[-1].append(_Token(kind, value[1:].removesuffix('"').replace('""', '"'), line))
        elif kind == "word":
            statements[-1].append(_Token(kind, value.lower(), line))
        elif value == ";":
            statements.append([])
        elif kind in ("number", "punct"):
            statements[-1].append(_Token(kind, value, line))
        line += sql_text.count("\n", position, end)
        position = end
    return [statement for statement in statements if statement]


def _closing(tokens: list[_Token], start: int) -> int:
    """Return the index of the bracket closing the one at ``start`` (or ``len(tokens)``)."""
    depth = 0
    for i in range(start, len(tokens)):
        if tokens[i].is_("(", "["):
            depth += 1
        elif tokens[i].is_(")", "]"):
            depth -= 1
            if depth == 0:
                return i
    return len(tokens)


def _group(tokens: list[_Token], start: int) -> tuple[list[_Token], int]:
    """Return the contents of the group at ``start`` and the index following it."""
    if start >= len(tokens) or not tokens[start].is_("("):
        return [], start
    end = _closing(tokens, start)
    return tokens[start + 1 : end], end + 1


def _split(tokens: list[_Token]) -> list[list[_Token]]:
    """Split on commas that are outside parentheses and brackets."""
    items: list[list[_Token]] = [[]]
    depth = 0
    for token in tokens:
        if token.is_("(", "["):
            depth += 1
        elif token.is_(")", "]"):
            depth -= 1
        if depth == 0 and token.is_(","):
            items.append([])
        else:
            items[-1].append(token)
    return [item for item in items if item]


def _top_level(tokens: list[_Token]) -> list[_Token]:
    """Return the tokens that are not inside any parentheses or brackets."""
    result = []
    depth = 0
    for token in tokens:
        if token.is_("(", "["):
            depth += 1
        elif token.is_(")", "]"):
            depth -= 1
        elif depth == 0:
            result.append(token)
    return result


def _has(tokens: list[_Token], start: int, *words: str) -> bool:
    """Return whether the unquoted ``words`` appear at ``start``."""
    part = tokens[start : start + len(words)]
    return len(part) == len(words) and all(token.is_(word) for token, word in zip(part, words))


def _skip(tokens: list[_Token], start: int, *words: str) -> int:
    return start + len(words) if _has(tokens, start, *words) else start


def _name(tokens: list[_Token], start: int) -> tuple[str, int]:
    """Read a possibly qualified name; the default ``public`` schema is dropped."""
    parts: list[str] = []
    i = start
    while i < len(tokens) and tokens[i].is_name:
        parts.append(tokens[i].value)
        i += 1
        if not (i < len(tokens) and tokens[i].is_(".")):
            break
        i += 1
    if len(parts) > 1 and parts[0] in ("public", "pg_catalog"):
        parts = parts[1:]
    return ".".join(parts), i


def _column_names(tokens: list[_Token]) -> list[str]:
    return [item[0].value for item in _split(tokens) if item[0].is_name]


# --- Columns ---------------------------------------------------------------


def _parse_type(tokens: list[_Token]) -> tuple[str, tuple[int, ...], bool]:
    """Return ``(type_name, numeric_modifiers, is_array)`` for a column type."""
    words: list[str] = []
    args: tuple[int, ...] = ()
    is_array = False
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.is_("("):
            body, i = _group(tokens, i)
            args = tuple(int(t.value) for t in body if t.kind == "number" and t.value.isdigit())
            continue
        if token.is_("[", "array"):
            is_array = True
            if token.is_("["):
                i = _closing(tokens, i)
        elif token.is_("."):
            words.clear()  # drop the schema qualifier
        elif token.is_name:
            words.append(token.value)
        i += 1
    name = " ".join(words)
    name = name.removesuffix(" without time zone")
    if name.endswith(" with time zone"):
        name = name.removesuffix(" with time zone") + "tz"
    return name, args, is_array


def _column_size(column: _Column) -> int | None:
    """Worst-case stored bytes; ``0`` means unbounded and ``None`` means unknown."""
    name, args = column.type_name, column.type_args
    if column.is_array or name in _UNBOUNDED_TYPES:
        return 0
    if name in _CHARACTER_TYPES:
        if args:
            return 4 * args[0] + 4
        return 0 if name in ("varchar", "character varying", "bpchar") else 8
    if name in ("numeric", "decimal"):
        return 8 + 2 * ((args[0] + 3) // 4 + 1) if args else 0
    if name in ("bit", "varbit", "bit varying"):
        if args:
            return 8 + (args[0] + 7) // 8
        return 9 if name == "bit" else 0
    return _FIXED_SIZES.get(name)


def _add_constraint_index(
    schema: _Schema, file: str, line: int, table: str, kind: str, name: str, columns: list[str]
) -> None:
    label = f"{kind} on {table}({', '.join(columns)})"
    keys = tuple(("column", column, 0) for column in columns)
    schema.indexes.append(_Index(file, line, label, name, table, keys))


def _column_definition(schema: _Schema, file: str, table: str, tokens: list[_Token]) -> None:
    if not tokens or not tokens[0].is_name:
        return
    name = tokens[0].value
    if (table, name) in schema.columns:
        return
    rest = tokens[1:]
    end = 0
    depth = 0
    while end < len(rest) and not (depth == 0 and rest[end].kind == "word" and rest[end].value in _COLUMN_CLAUSES):
        depth += rest[end].is_("(", "[") - rest[end].is_(")", "]")
        end += 1
    type_name, type_args, is_array = _parse_type(rest[:end])
    clauses = _top_level(rest[end:])
    primary = any(_has(clauses, i, "primary", "key") for i in range(len(clauses)))
    identity = any(_has(clauses, i, "as", "identity") for i in range(len(clauses)))
    # "NOT NULL" and a bare "NULL" decide nullability; "DEFAULT NULL" and "SET NULL" do not.
    stated = any(
        token.is_("null") and not (i and clauses[i - 1].is_("default", "set", "is"))
        for i, token in enumerate(clauses)
    )
    decided = primary or identity or stated or type_name in _SERIAL_TYPES
    schema.columns[table, name] = _Column(file, tokens[0].line, type_name, type_args, is_array, decided)
    if primary:
        _add_constraint_index(schema, file, tokens[0].line, table, "primary key", "", [name])
    if any(token.is_("unique") for token in clauses):
        _add_constraint_index(schema, file, tokens[0].line, table, "unique constraint", "", [name])


def _table_constraint(schema: _Schema, file: str, table: str, tokens: list[_Token]) -> bool:
    """Apply a table-level constraint; return ``False`` when ``tokens`` is not one."""
    if not (tokens[0].kind == "word" and tokens[0].value in _TABLE_CONSTRAINTS):
        return False
    line = tokens[0].line
    name, i = "", 0
    if tokens[0].is_("constraint"):
        name, i = _name(tokens, 1)
    if _has(tokens, i, "primary", "key"):
        kind, i = "primary key", i + 2
    elif _has(tokens, i, "unique"):
        kind, i = "unique constraint", _skip(tokens, i + 1, "nulls")
        i = _skip(tokens, _skip(tokens, i, "not"), "distinct")
    else:
        return True
    if _has(tokens, i, "using", "index"):
        index_name, _ = _name(tokens, i + 2)
        if kind == "primary key":
            for index in schema.indexes:
                if index.table == table and index.name == index_name:
                    schema.set_decided(table, [column for _, column, _ in index.keys])
        return True
    body, i = _group(tokens, i)
    columns = _column_names(body)
    if kind == "primary key":
        schema.set_decided(table, columns)
    if _has(tokens, i, "include"):
        columns += _column_names(_group(tokens, i + 1)[0])
    if columns:
        _add_constraint_index(schema, file, line, table, kind, name, columns)
    return True


# --- Statements --------------------------------------------------------------


def _create_table(schema: _Schema, file: str, tokens: list[_Token], i: int) -> None:
    i = _skip(tokens, i, "if", "not", "exists")
    table, i = _name(tokens, i)
    body, _ = _group(tokens, i)
    if not table or not body or table in schema.tables:
        return
    schema.tables.add(table)
    elements = _split(body)
    for element in elements:
        if not (element[0].is_("like") or element[0].kind == "word" and element[0].value in _TABLE_CONSTRAINTS):
            _column_definition(schema, file, table, element)
    # Constraints come second so they can refer to any column.
    for element in elements:
        _table_constraint(schema, file, table, element)


def _alter_table(schema: _Schema, file: str, tokens: list[_Token], i: int) -> None:
    i = _skip(tokens, _skip(tokens, i, "if", "exists"), "only")
    table, i = _name(tokens, i)
    for action in _split(tokens[i:]):
        if action[0].is_("add"):
            if len(action) == 1 or _table_constraint(schema, file, table, action[1:]):
                continue
            start = _skip(action, _skip(action, 1, "column"), "if", "not", "exists")
            _column_definition(schema, file, table, action[start:])
        elif action[0].is_("drop"):
            if _has(action, 1, "constraint"):
                name, _ = _name(action, _skip(action, 2, "if", "exists"))
                schema.indexes = [x for x in schema.indexes if (x.table, x.name) != (table, name)]
                continue
            name, _ = _name(action, _skip(action, _skip(action, 1, "column"), "if", "exists"))
            schema.columns.pop((table, name), None)
            schema.indexes = [
                x for x in schema.indexes if x.table != table or all(c != name for _, c, _ in x.keys)
            ]
        elif action[0].is_("alter"):
            name, start = _name(action, _skip(action, 1, "column"))
            column = schema.columns.get((table, name))
            if _has(action, start, "set", "not", "null") or _has(action, start, "add", "generated"):
                schema.set_decided(table, [name])
            elif _has(action, start, "drop", "not", "null"):
                if column:
                    column.decided = False
                    column.file, column.line = file, action[0].line
            elif column:
                start = _skip(action, start, "set", "data")
                if _has(action, start, "type"):
                    end = start + 1
                    while end < len(action) and not action[end].is_("using", "collate"):
                        end += 1
                    column.type_name, column.type_args, column.is_array = _parse_type(action[start + 1 : end])


def _mutable_calls(schema: _Schema, tokens: list[_Token]) -> list[str]:
    """Return the non-immutable functions and keywords used in an expression."""
    found = []
    i = 0
    while i < len(tokens):
        if not tokens[i].is_name:
            i += 1
            continue
        name, end = _name(tokens, i)
        is_call = end < len(tokens) and tokens[end].is_("(")
        if is_call and (name in _MUTABLE_FUNCTIONS or name in schema.mutable_functions):
            found.append(f"{name}()")
        elif tokens[i].kind == "word" and name in _MUTABLE_KEYWORDS:
            found.append(name.upper())
        i = end
    return found


def _index_key(element: list[_Token]) -> tuple[str, str, int, list[_Token]]:
    """Return ``(kind, column, length, expression_tokens)`` for one index element."""
    if element[0].is_("("):
        expression = _group(element, 0)[0]
    else:
        _, end = _name(element, 0)
        if not (end < len(element) and element[end].is_("(")):
            return "column", element[0].value, 0, []
        expression = element[: _closing(element, end) + 1]
    if len(expression) == 1 and expression[0].is_name:
        return "column", expression[0].value, 0, expression
    function, end = _name(expression, 0)
    args = _split(_group(expression, end)[0])
    if function == "md5":
        return "fixed", "", 36, expression
    if args and len(args[0]) == 1 and args[0][0].is_name:
        if function in ("lower", "upper") and len(args) == 1:
            return "column", args[0][0].value, 0, expression
        if function in ("left", "substr", "substring") and len(args) > 1:
            length = args[-1]
            if (function == "left" or len(args) == 3) and len(length) == 1 and length[0].value.isdigit():
                return "fixed", "", 4 * int(length[0].value) + 4, expression
    return "unknown", "", 0, expression


def _create_index(schema: _Schema, file: str, tokens: list[_Token], i: int) -> None:
    line = tokens[0].line
    i = _skip(tokens, _skip(tokens, i, "concurrently"), "if", "not", "exists")
    name = ""
    if not _has(tokens, i, "on"):
        name, i = _name(tokens, i)
    if not _has(tokens, i, "on"):
        return
    table, i = _name(tokens, _skip(tokens, i + 1, "only"))
    method = "btree"
    if _has(tokens, i, "using") and i + 1 < len(tokens):
        method, i = tokens[i + 1].value, i + 2
    body, i = _group(tokens, i)
    if not body:
        return
    keys = []
    calls: list[str] = []
    for element in _split(body):
        kind, column, length, expression = _index_key(element)
        keys.append((kind, column, length))
        calls += _mutable_calls(schema, expression)
    if _has(tokens, i, "include"):
        included, i = _group(tokens, i + 1)
        keys += [("column", column, 0) for column in _column_names(included)]
    while i < len(tokens) and not tokens[i].is_("where"):
        i = _closing(tokens, i) + 1 if tokens[i].is_("(") else i + 1
    calls += _mutable_calls(schema, tokens[i + 1 :])

    label = f"index {name} on {table}" if name else f"index on {table}"
    for call in sorted(set(calls)):
        schema.report(file, line, "volatile_index_expression", ERROR, f"{label} uses non-immutable {call}")
    if method == "btree":
        schema.indexes.append(_Index(file, line, label, name, table, tuple(keys)))


def _function_volatility(schema: _Schema, tokens: list[_Token], i: int) -> None:
    name, end = _name(tokens, i)
    words = _top_level(tokens[end:])
    if any(token.is_("immutable") for token in words):
        schema.mutable_functions.discard(name)
    elif tokens[0].is_("create") or any(token.is_("stable", "volatile") for token in words):
        schema.mutable_functions.add(name)


def _drop(schema: _Schema, tokens: list[_Token]) -> None:
    if not (_has(tokens, 1, "table") or _has(tokens, 1, "index")):
        return
    start = _skip(tokens, _skip(tokens, 2, "concurrently"), "if", "exists")
    names = {_name(item, 0)[0] for item in _split(tokens[start:])}
    if tokens[1].is_("index"):
        schema.indexes = [x for x in schema.indexes if x.name not in names]
        return
    schema.tables -= names
    schema.columns = {key: column for key, column in schema.columns.items() if key[0] not in names}
    schema.indexes = [x for x in schema.indexes if x.table not in names]


def _statement(schema: _Schema, file: str, tokens: list[_Token]) -> None:
    if tokens[0].is_("drop"):
        _drop(schema, tokens)
    elif _has(tokens, 0, "alter", "table"):
        _alter_table(schema, file, tokens, 2)
    elif _has(tokens, 0, "alter", "function"):
        _function_volatility(schema, tokens, 2)
    elif tokens[0].is_("create"):
        i = _skip(tokens, 1, "or", "replace")
        while i < len(tokens) and tokens[i].is_("global", "local", "temp", "temporary", "unlogged", "unique"):
            i += 1
        if _has(tokens, i, "table"):
            _create_table(schema, file, tokens, i + 1)
        elif _has(tokens, i, "index"):
            _create_index(schema, file, tokens, i + 1)
        elif _has(tokens, i, "function"):
            _function_volatility(schema, tokens, i + 1)


def _check_key_size(schema: _Schema, index: _Index) -> None:
    total = 0
    unbounded = []
    for kind, name, length in index.keys:
        if kind == "fixed":
            total += length
        elif kind == "column" and (column := schema.columns.get((index.table, name))):
            size = _column_size(column)
            if size == 0:
                unbounded.append(name)
            else:
                total += size or 0
    if total > BTREE_KEY_LIMIT:
        message = f"{index.label} can need {total} bytes, over the {BTREE_KEY_LIMIT} byte B-tree limit"
        schema.report(index.file, index.line, "unsafe_btree_key", ERROR, message)
    elif unbounded:
        message = (
            f"{index.label} has unbounded column {', '.join(unbounded)} "
            f"that can exceed the {BTREE_KEY_LIMIT} byte B-tree limit"
        )
        schema.report(index.file, index.line, "unsafe_btree_key", WARNING, message)


def _lint(files: list[tuple[str, str]]) -> list[DdlLintFinding]:
    schema = _Schema()
    for file, sql_text in files:
        for tokens in _statements(sql_text):
            _statement(schema, file, tokens)
    for (table, name), column in schema.columns.items():
        if not column.decided:
            message = f"column {table}.{name} is missing NOT NULL (declare NULL if intended)"
            schema.report(column.file, column.line, "missing_not_null", WARNING, message)
    for index in schema.indexes:
        _check_key_size(schema, index)
    file_order = {name: position for position, (name, _) in enumerate(files)}
    return sorted(
        schema.findings,
        key=lambda f: (file_order[f.file], f.line, RULES.index(f.rule), f.message),
    )


def lint_ddl(name: str, sql_text: str) -> list[DdlLintFinding]:
    """Lint one DDL ``sql_text`` reported under file ``name``.

    Findings are ordered by line, then by ``RULES`` order, then message.
    """
    return _lint([(name, sql_text)])


def lint_ddl_files(files_map: dict[str, str]) -> list[DdlLintFinding]:
    """Lint ``{file_name: sql_text}`` files as one schema history.

    Files are processed in sorted name order. Findings are ordered by file
    name, then as in :func:`lint_ddl`.
    """
    return _lint(sorted(files_map.items()))
