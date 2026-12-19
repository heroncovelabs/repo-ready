"""Statically audit SQL migration scripts for production lock and data-loss hazards.

Each migration is split into statements (comments removed, string literal
contents blanked so they cannot trigger rules) and checked by these rules:

- ``drop_table`` (error): ``DROP TABLE`` without an ``IF EXISTS`` guard;
- ``drop_column`` (error): ``ALTER TABLE ... DROP [COLUMN]`` without an
  ``IF EXISTS`` guard;
- ``add_column_not_null`` (error): ``ADD [COLUMN] ... NOT NULL`` without a
  ``DEFAULT``, which fails or rewrites the table when rows already exist;
- ``create_index_not_concurrent`` (warning): ``CREATE INDEX`` without
  ``CONCURRENTLY``, which blocks writes while the index builds;
- ``truncate`` (error): any ``TRUNCATE`` statement;
- ``unindexed_foreign_key`` (warning): a foreign key whose columns are not the
  leading columns of any index, primary key or unique constraint on the
  referencing table;
- ``non_idempotent_ddl`` (warning): ``CREATE TABLE``, ``CREATE INDEX`` or
  ``ADD COLUMN`` without ``IF NOT EXISTS``.

The dialect understood is PostgreSQL-flavoured DDL. Only the Python standard
library is used and results are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = ["RULES", "SqlAuditFinding", "audit_migration_directory", "audit_sql_migration"]

ERROR = "error"
WARNING = "warning"

# Rule identifiers in the order findings on the same line are reported.
RULES = (
    "drop_table",
    "drop_column",
    "add_column_not_null",
    "create_index_not_concurrent",
    "truncate",
    "unindexed_foreign_key",
    "non_idempotent_ddl",
)

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_IDENT = r'(?:"(?:[^"]|"")+"|[\w$]+)(?:\s*\.\s*(?:"(?:[^"]|"")+"|[\w$]+))*'
_FLAGS = re.IGNORECASE | re.DOTALL

_DOLLAR_TAG = re.compile(r"\$(?:[A-Za-z_]\w*)?\$")
_IDENT_PART = re.compile(r'"((?:[^"]|"")+)"|([^.\s]+)')

_DROP_TABLE = re.compile(rf"DROP\s+TABLE\s+(IF\s+EXISTS\s+)?({_IDENT}(?:\s*,\s*{_IDENT})*)", _FLAGS)
_TRUNCATE = re.compile(rf"TRUNCATE\s+(?:TABLE\s+)?(?:ONLY\s+)?({_IDENT}(?:\s*,\s*{_IDENT})*)", _FLAGS)
_CREATE_INDEX = re.compile(
    rf"CREATE\s+(?:UNIQUE\s+)?INDEX\s+(CONCURRENTLY\s+)?(IF\s+NOT\s+EXISTS\s+)?(?:{_IDENT}\s+)?"
    rf"ON\s+(?:ONLY\s+)?({_IDENT})(.*)",
    _FLAGS,
)
_CREATE_TABLE = re.compile(
    rf"CREATE\s+(?:(?:GLOBAL|LOCAL)\s+)?(?:(?:TEMP|TEMPORARY|UNLOGGED)\s+)?TABLE\s+"
    rf"(IF\s+NOT\s+EXISTS\s+)?({_IDENT})(.*)",
    _FLAGS,
)
_ALTER_TABLE = re.compile(rf"ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?({_IDENT})\s+(.*)", _FLAGS)
_TABLE_CONSTRAINT = re.compile(
    rf"(?:CONSTRAINT\s+{_IDENT}\s+)?(PRIMARY\s+KEY|UNIQUE|FOREIGN\s+KEY|CHECK|EXCLUDE)\b\s*(.*)", _FLAGS
)
_ADD = re.compile(r"ADD\s+(.*)", _FLAGS)
_ADD_COLUMN = re.compile(rf"(?:COLUMN\s+)?(IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s*(.*)", _FLAGS)
_DROP_COLUMN = re.compile(rf"DROP\s+(?!CONSTRAINT\b)(?:COLUMN\s+)?(IF\s+EXISTS\s+)?({_IDENT})", _FLAGS)
_NOT_NULL = re.compile(r"\bNOT\s+NULL\b", _FLAGS)
_DEFAULT = re.compile(r"\bDEFAULT\b", _FLAGS)
_REFERENCES = re.compile(r"\bREFERENCES\b", _FLAGS)
_INLINE_KEY = re.compile(r"\b(?:PRIMARY\s+KEY|UNIQUE)\b", _FLAGS)
_NON_COLUMN_ELEMENT = re.compile(r"(?:LIKE|INHERITS)\b", _FLAGS)


@dataclass(frozen=True)
class SqlAuditFinding:
    """One hazard found in a migration: ``line`` is the 1-based line the statement starts on."""

    file: str
    line: int
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class _ForeignKey:
    file: str
    line: int
    table: str
    columns: tuple[str, ...]


def _quoted_end(text: str, start: int, quote: str) -> int:
    """Return the index just past the quote closing the one at ``start`` (doubled quotes escape)."""
    i = start + 1
    while True:
        end = text.find(quote, i)
        if end == -1:
            return len(text)
        if text.startswith(quote * 2, end):
            i = end + 2
            continue
        return end + 1


def _split_statements(sql_text: str) -> list[tuple[int, str]]:
    """Return ``(start_line, statement)`` pairs with comments removed and whitespace collapsed.

    String literals (single-quoted and dollar-quoted) are replaced by ``''`` so
    their contents cannot match any rule; quoted identifiers are kept.
    """
    statements: list[tuple[int, str]] = []
    parts: list[str] = []
    start_line: int | None = None
    line = 1
    i = 0
    length = len(sql_text)

    def flush() -> None:
        nonlocal start_line
        statement = " ".join("".join(parts).split())
        if statement:
            statements.append((start_line, statement))
        parts.clear()
        start_line = None

    while i < length:
        char = sql_text[i]
        if sql_text.startswith("--", i):
            end = sql_text.find("\n", i)
            i = length if end == -1 else end
            parts.append(" ")
            continue
        if sql_text.startswith("/*", i):
            end = sql_text.find("*/", i + 2)
            end = length if end == -1 else end + 2
            line += sql_text.count("\n", i, end)
            i = end
            parts.append(" ")
            continue
        if char.isspace():
            line += char == "\n"
            parts.append(" ")
            i += 1
            continue
        if char == ";":
            flush()
            i += 1
            continue
        if start_line is None:
            start_line = line
        if char in "'\"":
            end = _quoted_end(sql_text, i, char)
            parts.append("''" if char == "'" else sql_text[i:end])
        elif char == "$" and (tag := _DOLLAR_TAG.match(sql_text, i)) and not (i and sql_text[i - 1].isalnum()):
            close = sql_text.find(tag.group(), tag.end())
            end = length if close == -1 else close + len(tag.group())
            parts.append("''")
        else:
            end = i + 1
            parts.append(char)
        line += sql_text.count("\n", i, end)
        i = end
    flush()
    return statements


def _ident(raw: str) -> str:
    """Normalise an identifier: unquote quoted parts, lower-case unquoted ones."""
    return ".".join(
        quoted.replace('""', '"') if quoted else bare.lower() for quoted, bare in _IDENT_PART.findall(raw)
    )


def _names(text: str) -> str:
    """Normalise a comma-separated list of identifiers for a message."""
    return ", ".join(_ident(name) for name in _split_top_level(text))


def _split_top_level(text: str) -> list[str]:
    """Split ``text`` on commas that are outside parentheses and quoted identifiers."""
    items: list[str] = []
    depth = 0
    start = 0
    i = 0
    while i < len(text):
        char = text[i]
        if char == '"':
            i = _quoted_end(text, i, char)
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            items.append(text[start:i].strip())
            start = i + 1
        i += 1
    items.append(text[start:].strip())
    return [item for item in items if item]


def _paren_body(text: str) -> str | None:
    """Return the contents of the first balanced parenthesised group in ``text``."""
    open_at = text.find("(")
    if open_at == -1:
        return None
    depth = 0
    for i in range(open_at, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[open_at + 1 : i]
    return text[open_at + 1 :]


def _column_list(text: str) -> tuple[str, ...]:
    """Return the identifiers of a ``(col, ...)`` list; expressions end the list."""
    body = _paren_body(text) or ""
    columns = []
    for item in _split_top_level(body):
        match = re.fullmatch(rf"({_IDENT})(?:\s+.*)?", item, _FLAGS)
        if not match or "(" in item:
            break
        columns.append(_ident(match.group(1)))
    return tuple(columns)


class _Scan:
    """Collected findings, indexed column prefixes and foreign keys across migrations."""

    def __init__(self) -> None:
        self.findings: list[SqlAuditFinding] = []
        self.indexes: set[tuple[str, tuple[str, ...]]] = set()
        self.foreign_keys: list[_ForeignKey] = []

    def report(self, file: str, line: int, rule: str, severity: str, message: str) -> None:
        self.findings.append(SqlAuditFinding(file, line, rule, severity, message))

    def add_index(self, table: str, columns: tuple[str, ...]) -> None:
        if columns:
            self.indexes.add((table, columns))

    def add_foreign_key(self, file: str, line: int, table: str, columns: tuple[str, ...]) -> None:
        if columns:
            self.foreign_keys.append(_ForeignKey(file, line, table, columns))

    def is_indexed(self, table: str, columns: tuple[str, ...]) -> bool:
        return any(
            indexed_table == table and indexed[: len(columns)] == columns
            for indexed_table, indexed in self.indexes
        )


def _table_constraint(scan: _Scan, file: str, line: int, table: str, text: str) -> bool:
    """Record a table-level constraint; return ``False`` when ``text`` is not one."""
    match = _TABLE_CONSTRAINT.fullmatch(text)
    if not match:
        return False
    kind = " ".join(match.group(1).upper().split())
    columns = _column_list(match.group(2))
    if kind in ("PRIMARY KEY", "UNIQUE"):
        scan.add_index(table, columns)
    elif kind == "FOREIGN KEY":
        scan.add_foreign_key(file, line, table, columns)
    return True


def _column_definition(scan: _Scan, file: str, line: int, table: str, column: str, definition: str) -> None:
    if _INLINE_KEY.search(definition):
        scan.add_index(table, (column,))
    if _REFERENCES.search(definition):
        scan.add_foreign_key(file, line, table, (column,))


def _audit_create_table(scan: _Scan, file: str, line: int, match: re.Match) -> None:
    table = _ident(match.group(2))
    if not match.group(1):
        scan.report(file, line, "non_idempotent_ddl", WARNING, f"CREATE TABLE {table} without IF NOT EXISTS")
    rest = match.group(3).lstrip()
    if not rest.startswith("("):
        return
    for element in _split_top_level(_paren_body(rest) or ""):
        if _NON_COLUMN_ELEMENT.match(element) or _table_constraint(scan, file, line, table, element):
            continue
        column_match = re.match(rf"({_IDENT})\s*(.*)", element, _FLAGS)
        if column_match:
            _column_definition(scan, file, line, table, _ident(column_match.group(1)), column_match.group(2))


def _audit_add(scan: _Scan, file: str, line: int, table: str, text: str) -> None:
    if _table_constraint(scan, file, line, table, text):
        return
    match = _ADD_COLUMN.fullmatch(text)
    if not match:
        return
    column = _ident(match.group(2))
    definition = match.group(3)
    if _NOT_NULL.search(definition) and not _DEFAULT.search(definition):
        scan.report(
            file,
            line,
            "add_column_not_null",
            ERROR,
            f"ADD COLUMN {table}.{column} is NOT NULL without a DEFAULT",
        )
    if not match.group(1):
        scan.report(
            file, line, "non_idempotent_ddl", WARNING, f"ADD COLUMN {table}.{column} without IF NOT EXISTS"
        )
    _column_definition(scan, file, line, table, column, definition)


def _audit_alter_table(scan: _Scan, file: str, line: int, match: re.Match) -> None:
    table = _ident(match.group(1))
    for action in _split_top_level(match.group(2)):
        add = _ADD.fullmatch(action)
        if add:
            _audit_add(scan, file, line, table, add.group(1))
            continue
        drop = _DROP_COLUMN.match(action)
        if drop and not drop.group(1):
            column = _ident(drop.group(2))
            scan.report(
                file, line, "drop_column", ERROR, f"DROP COLUMN {table}.{column} without IF EXISTS guard"
            )


def _audit_create_index(scan: _Scan, file: str, line: int, match: re.Match) -> None:
    table = _ident(match.group(3))
    if not match.group(1):
        scan.report(
            file,
            line,
            "create_index_not_concurrent",
            WARNING,
            f"CREATE INDEX on {table} without CONCURRENTLY blocks writes while it builds",
        )
    if not match.group(2):
        scan.report(file, line, "non_idempotent_ddl", WARNING, f"CREATE INDEX on {table} without IF NOT EXISTS")
    scan.add_index(table, _column_list(match.group(4)))


def _audit_statement(scan: _Scan, file: str, line: int, statement: str) -> None:
    if match := _DROP_TABLE.match(statement):
        if not match.group(1):
            tables = _names(match.group(2))
            scan.report(file, line, "drop_table", ERROR, f"DROP TABLE {tables} without IF EXISTS guard")
    elif match := _TRUNCATE.match(statement):
        scan.report(file, line, "truncate", ERROR, f"TRUNCATE {_names(match.group(1))} deletes every row")
    elif match := _CREATE_INDEX.match(statement):
        _audit_create_index(scan, file, line, match)
    elif match := _CREATE_TABLE.match(statement):
        _audit_create_table(scan, file, line, match)
    elif match := _ALTER_TABLE.match(statement):
        _audit_alter_table(scan, file, line, match)


def _audit(files: list[tuple[str, str]]) -> list[SqlAuditFinding]:
    scan = _Scan()
    for name, sql_text in files:
        for line, statement in _split_statements(sql_text):
            _audit_statement(scan, name, line, statement)
    for key in scan.foreign_keys:
        if not scan.is_indexed(key.table, key.columns):
            columns = ", ".join(key.columns)
            scan.report(
                key.file,
                key.line,
                "unindexed_foreign_key",
                WARNING,
                f"foreign key {key.table}({columns}) has no supporting index",
            )
    file_order = {name: index for index, (name, _) in enumerate(files)}
    return sorted(scan.findings, key=lambda f: (file_order[f.file], f.line, _RULE_ORDER[f.rule], f.message))


def audit_sql_migration(name: str, sql_text: str) -> list[SqlAuditFinding]:
    """Audit one migration ``sql_text`` reported under file ``name``.

    Findings are ordered by line, then by ``RULES`` order, then message.
    """
    return _audit([(name, sql_text)])


def audit_migration_directory(files_map: dict[str, str]) -> list[SqlAuditFinding]:
    """Audit ``{file_name: sql_text}`` migrations as one schema history.

    Files are processed in sorted name order, and an index created in any file
    satisfies a foreign key declared in any other. Findings are ordered by file
    name, then as in :func:`audit_sql_migration`.
    """
    return _audit(sorted(files_map.items()))
