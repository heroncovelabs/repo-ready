"""Lint PostgreSQL and SQLite migration scripts for risky statements.

``lint_sql_migration(sql, dialect)`` scans the text of one migration -- nothing
is read from disk or executed -- and returns :class:`SqlLintFinding` records
for:

- ``unguarded-drop-table`` (error): ``DROP TABLE`` without ``IF EXISTS``, which
  fails when the migration is replayed against a database that never had the
  table;
- ``missing-if-not-exists`` (warning): a ``CREATE`` of a table, index or other
  object that supports ``IF NOT EXISTS`` but does not use it;
- ``table-rewriting-alter`` (warning): an ``ALTER TABLE`` action that rewrites
  every row while holding an exclusive lock.  For SQLite, actions the engine
  does not support at all (and that therefore need a manual table rebuild) are
  reported with severity error.

Guarded object kinds
--------------------
- PostgreSQL: ``TABLE`` (including ``TEMP``/``UNLOGGED``), ``INDEX``
  (including ``UNIQUE`` and ``CONCURRENTLY``), ``SEQUENCE``, ``SCHEMA`` and
  ``EXTENSION``;
- SQLite: ``TABLE`` (including ``TEMP`` and ``VIRTUAL``), ``INDEX``, ``VIEW``
  and ``TRIGGER``.

Table-rewriting actions
-----------------------
- PostgreSQL: ``ALTER COLUMN ... TYPE``, ``ADD COLUMN`` with a volatile
  default, a ``serial`` type or a ``GENERATED`` clause, ``SET LOGGED``,
  ``SET UNLOGGED`` and ``SET ACCESS METHOD``.  Comma-separated actions of one
  statement are checked individually.
- SQLite: ``DROP COLUMN`` rewrites the table; ``ALTER COLUMN``,
  ``ADD CONSTRAINT``, ``DROP CONSTRAINT`` and ``ADD PRIMARY KEY`` are not
  supported and require rebuilding the table by hand.

Comments, string literals, quoted identifiers and (for PostgreSQL)
dollar-quoted bodies are understood, so keywords inside them never trigger a
finding and semicolons inside them never split a statement.  SQLite trigger
bodies (``BEGIN ... END``) are kept as one statement.

Findings are reported in statement order and, within one statement, in the
order of the list above, so the result depends only on the input.

Errors
------
``TypeError`` when ``sql`` or ``dialect`` is not a string and ``ValueError``
for an unknown dialect or an unterminated comment, string, quoted identifier
or dollar-quoted body.  Error messages never echo the SQL text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "DIALECTS",
    "SqlLintFinding",
    "lint_sql_migration",
]

#: Dialects understood by :func:`lint_sql_migration`.
DIALECTS = ("postgresql", "sqlite")

_IDENT = r'(?:"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\]|[^\s.,()"`\[]+)'
_NAME = rf"{_IDENT}(?:\s?\.\s?{_IDENT})*"

_DROP_TABLE = re.compile(r"^DROP TABLE\b(?P<guard> IF EXISTS\b)?")
_CREATE = {
    "postgresql": re.compile(
        r"^CREATE (?:(?:GLOBAL|LOCAL) )?(?:(?:TEMP|TEMPORARY|UNLOGGED) )?"
        r"(?P<kind>TABLE|SEQUENCE)\b(?P<guard> IF NOT EXISTS\b)?"
        r"|^CREATE (?:UNIQUE )?(?P<index>INDEX)(?: CONCURRENTLY)?\b"
        r"(?P<index_guard> IF NOT EXISTS\b)?"
        r"|^CREATE (?P<other>SCHEMA|EXTENSION)\b(?P<other_guard> IF NOT EXISTS\b)?"
    ),
    "sqlite": re.compile(
        r"^CREATE (?:(?:TEMP|TEMPORARY|VIRTUAL) )?"
        r"(?P<kind>TABLE|VIEW|TRIGGER)\b(?P<guard> IF NOT EXISTS\b)?"
        r"|^CREATE (?:UNIQUE )?(?P<index>INDEX)\b(?P<index_guard> IF NOT EXISTS\b)?"
    ),
}
#: (object kind group, guard group) pairs of the ``_CREATE`` patterns.
_CREATE_GROUPS = (("kind", "guard"), ("index", "index_guard"), ("other", "other_guard"))
_ALTER_TABLE = re.compile(rf"^ALTER TABLE (?:IF EXISTS )?(?:ONLY )?{_NAME} (?P<actions>.+)$")

_PG_TYPE_CHANGE = re.compile(rf"^ALTER (?:COLUMN )?{_NAME} (?:SET DATA )?TYPE\b")
_PG_ADD_COLUMN = re.compile(
    r"^ADD (?!(?:CONSTRAINT|PRIMARY|UNIQUE|FOREIGN|CHECK|EXCLUDE)\b)"
)
_PG_VOLATILE_DEFAULT = re.compile(
    r"\bDEFAULT\b.*\b(?:RANDOM|GEN_RANDOM_UUID|UUID_GENERATE_V1|UUID_GENERATE_V1MC"
    r"|UUID_GENERATE_V4|CLOCK_TIMESTAMP|TIMEOFDAY|NEXTVAL) ?\("
)
_PG_SERIAL = re.compile(r"\b(?:SMALLSERIAL|SERIAL|BIGSERIAL|SERIAL2|SERIAL4|SERIAL8)\b")
_PG_GENERATED = re.compile(r"\bGENERATED\b")
_PG_STORAGE_CHANGE = re.compile(r"^SET (?:LOGGED|UNLOGGED|ACCESS METHOD)\b")

_SQLITE_DROP_COLUMN = re.compile(r"^DROP\b")
_SQLITE_UNSUPPORTED = re.compile(
    r"^(?:ALTER (?:COLUMN )?|ADD CONSTRAINT\b|DROP CONSTRAINT\b|ADD PRIMARY KEY\b)"
)

_DOLLAR_TAG = re.compile(r"\$(?:[A-Za-z_][A-Za-z0-9_]*)?\$")
_TRIGGER_START = re.compile(r"^CREATE (?:(?:TEMP|TEMPORARY) )?TRIGGER\b")
_BLOCK_OPEN = re.compile(r"\b(?:BEGIN|CASE)\b")
_BLOCK_CLOSE = re.compile(r"\bEND\b")


@dataclass(frozen=True)
class SqlLintFinding:
    """One lint problem found in a migration statement.

    ``statement`` is the 1-based index of the statement in the script and
    ``line`` the 1-based line on which it starts.
    """

    code: str
    severity: str
    statement: int
    line: int
    message: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the finding."""
        return {
            "code": self.code,
            "severity": self.severity,
            "statement": self.statement,
            "line": self.line,
            "message": self.message,
        }


@dataclass(frozen=True)
class _Statement:
    """A statement with literals masked, whitespace collapsed and upper-cased."""

    index: int
    line: int
    text: str


def lint_sql_migration(sql: str, dialect: str = "postgresql") -> list[SqlLintFinding]:
    """Return the lint findings for the migration script ``sql``.

    Raises ``TypeError`` for non-string arguments and ``ValueError`` for an
    unknown dialect or unterminated quoting.
    """
    if not isinstance(sql, str):
        raise TypeError(f"sql must be a string, got {type(sql).__name__}")
    if not isinstance(dialect, str):
        raise TypeError(f"dialect must be a string, got {type(dialect).__name__}")
    if dialect not in DIALECTS:
        raise ValueError("dialect must be 'postgresql' or 'sqlite'")

    findings: list[SqlLintFinding] = []
    for statement in _split_statements(sql, dialect):
        findings.extend(_check_drop_table(statement))
        findings.extend(_check_create(statement, dialect))
        findings.extend(_check_alter(statement, dialect))
    return findings


def _finding(code: str, severity: str, statement: _Statement, message: str) -> SqlLintFinding:
    return SqlLintFinding(
        code=code,
        severity=severity,
        statement=statement.index,
        line=statement.line,
        message=message,
    )


def _check_drop_table(statement: _Statement) -> list[SqlLintFinding]:
    match = _DROP_TABLE.match(statement.text)
    if match is None or match.group("guard"):
        return []
    return [
        _finding(
            "unguarded-drop-table",
            "error",
            statement,
            "DROP TABLE without IF EXISTS fails when the table is absent",
        )
    ]


def _check_create(statement: _Statement, dialect: str) -> list[SqlLintFinding]:
    match = _CREATE[dialect].match(statement.text)
    if match is None:
        return []
    groups = match.groupdict()
    for kind_group, guard_group in _CREATE_GROUPS:
        kind = groups.get(kind_group)
        if kind:
            if groups.get(guard_group):
                return []
            return [
                _finding(
                    "missing-if-not-exists",
                    "warning",
                    statement,
                    f"CREATE {kind} without IF NOT EXISTS fails when the object exists",
                )
            ]
    return []


def _check_alter(statement: _Statement, dialect: str) -> list[SqlLintFinding]:
    match = _ALTER_TABLE.match(statement.text)
    if match is None:
        return []
    actions = match.group("actions")
    if dialect == "sqlite":
        return _check_sqlite_action(statement, actions)
    findings: list[SqlLintFinding] = []
    for action in _split_top_level(actions):
        reason = _pg_rewrite_reason(action)
        if reason is not None:
            findings.append(
                _finding(
                    "table-rewriting-alter",
                    "warning",
                    statement,
                    f"{reason} rewrites the whole table under an exclusive lock",
                )
            )
    return findings


def _pg_rewrite_reason(action: str) -> str | None:
    """Describe why a PostgreSQL ``ALTER TABLE`` action rewrites the table."""
    if _PG_TYPE_CHANGE.match(action):
        return "changing a column type"
    if _PG_STORAGE_CHANGE.match(action):
        return "changing table persistence or access method"
    if _PG_ADD_COLUMN.match(action):
        if _PG_VOLATILE_DEFAULT.search(action):
            return "adding a column with a volatile default"
        if _PG_SERIAL.search(action):
            return "adding a serial column"
        if _PG_GENERATED.search(action):
            return "adding a generated column"
    return None


def _check_sqlite_action(statement: _Statement, action: str) -> list[SqlLintFinding]:
    if _SQLITE_UNSUPPORTED.match(action):
        return [
            _finding(
                "table-rewriting-alter",
                "error",
                statement,
                "SQLite does not support this ALTER TABLE action; the table must be rebuilt",
            )
        ]
    if _SQLITE_DROP_COLUMN.match(action):
        return [
            _finding(
                "table-rewriting-alter",
                "warning",
                statement,
                "dropping a column rewrites the whole table in SQLite",
            )
        ]
    return []


def _split_top_level(text: str) -> list[str]:
    """Split ``text`` on commas that are not nested in parentheses."""
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for char in text:
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(depth - 1, 0)
        elif char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    parts.append("".join(current).strip())
    return [part for part in parts if part]


def _split_statements(sql: str, dialect: str) -> list[_Statement]:
    """Split ``sql`` into statements, masking comments and literals."""
    statements: list[_Statement] = []
    buffer: list[str] = []
    start_line: int | None = None
    line = 1
    pos = 0
    length = len(sql)

    def flush() -> None:
        nonlocal buffer, start_line
        text = " ".join("".join(buffer).split()).upper()
        if text and start_line is not None:
            statements.append(_Statement(len(statements) + 1, start_line, text))
        buffer = []
        start_line = None

    while pos < length:
        char = sql[pos]
        if sql.startswith("--", pos):
            end = sql.find("\n", pos)
            pos = length if end == -1 else end
            buffer.append(" ")
            continue
        if sql.startswith("/*", pos):
            end = _comment_end(sql, pos, nested=dialect == "postgresql")
            line += sql.count("\n", pos, end)
            pos = end
            buffer.append(" ")
            continue
        if start_line is None and not char.isspace() and char != ";":
            start_line = line
        if char == "'":
            end = _quoted_end(sql, pos, "'", backslash=_is_escape_string(buffer, dialect))
            line += sql.count("\n", pos, end)
            pos = end
            buffer.append("''")
            continue
        if char in "\"`" or (char == "[" and dialect == "sqlite"):
            closer = "]" if char == "[" else char
            end = _quoted_end(sql, pos, closer, backslash=False)
            line += sql.count("\n", pos, end)
            buffer.append(sql[pos:end])
            pos = end
            continue
        if char == "$" and dialect == "postgresql" and not _ends_with_word(buffer):
            tag = _DOLLAR_TAG.match(sql, pos)
            if tag is not None:
                close = sql.find(tag.group(), tag.end())
                if close == -1:
                    raise ValueError("unterminated dollar-quoted body")
                end = close + len(tag.group())
                line += sql.count("\n", pos, end)
                pos = end
                buffer.append("$$")
                continue
        if char == ";" and not _inside_trigger_body(buffer, dialect):
            flush()
            pos += 1
            continue
        if char == "\n":
            line += 1
        buffer.append(char)
        pos += 1
    flush()
    return statements


def _comment_end(sql: str, pos: int, *, nested: bool) -> int:
    """Return the index just past the block comment starting at ``pos``."""
    depth = 0
    index = pos
    while index < len(sql):
        if sql.startswith("/*", index):
            depth = depth + 1 if nested or depth == 0 else depth
            index += 2
        elif sql.startswith("*/", index):
            depth -= 1
            index += 2
            if depth == 0:
                return index
        else:
            index += 1
    raise ValueError("unterminated block comment")


def _quoted_end(sql: str, pos: int, closer: str, *, backslash: bool) -> int:
    """Return the index just past the quoted token starting at ``pos``."""
    index = pos + 1
    while index < len(sql):
        char = sql[index]
        if backslash and char == "\\":
            index += 2
            continue
        if char == closer:
            if closer != "]" and sql.startswith(closer * 2, index):
                index += 2
                continue
            return index + 1
        index += 1
    raise ValueError("unterminated quoted string or identifier")


def _is_escape_string(buffer: list[str], dialect: str) -> bool:
    """``True`` for a PostgreSQL ``E'...'`` string, which honours backslashes."""
    if dialect != "postgresql" or not buffer or buffer[-1] not in ("E", "e"):
        return False
    return len(buffer) < 2 or not _is_word_char(buffer[-2][-1:])


def _ends_with_word(buffer: list[str]) -> bool:
    """``True`` when the buffer ends inside an identifier such as ``a$b``."""
    return bool(buffer) and _is_word_char(buffer[-1][-1:])


def _is_word_char(char: str) -> bool:
    return char.isalnum() or char in ("_", "$")


def _inside_trigger_body(buffer: list[str], dialect: str) -> bool:
    """``True`` while a SQLite ``CREATE TRIGGER ... BEGIN`` block is open."""
    if dialect != "sqlite":
        return False
    text = " ".join("".join(buffer).split()).upper()
    if not _TRIGGER_START.match(text):
        return False
    return len(_BLOCK_OPEN.findall(text)) > len(_BLOCK_CLOSE.findall(text))
