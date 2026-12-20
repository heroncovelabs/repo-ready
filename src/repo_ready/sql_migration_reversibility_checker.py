"""Check SQL migrations for a paired down/rollback file and irreversible statements.

Pure standard library and purely static: SQL text is tokenised with a small
scanner and never executed.

:func:`checkSqlMigrationReversibility` accepts a collection of SQL migration
files and returns a deterministic :class:`MigrationReversibilityReport`.  Each
migration is classified as either an **up** migration (the forward change) or a
**down/rollback** migration (the change's reversal):

- a file whose base name ends in ``.down.sql``, ``_down.sql``,
  ``.rollback.sql``, ``_rollback.sql``, ``.revert.sql`` or ``_revert.sql`` is a
  down/rollback migration;
- a file that lives under a ``down`` or ``rollback`` directory is a
  down/rollback migration;
- any other ``.sql`` file is an up migration, including files that carry an
  explicit ``.up.sql`` suffix (the marker is stripped to pair the two sides).

Up and down files are paired by their *key*: the directory they live in plus
the base name with its role suffix removed.  ``0001_create_users.up.sql`` and
``0001_create_users.down.sql`` therefore share the key
``0001_create_users``, as do ``0001_create_users.sql`` and
``0001_create_users.rollback.sql``.  A file under ``down/`` pairs with the
same-named file in the sibling ``up/`` directory (or directly in the parent
directory), so ``migrations/down/0001_create_users.sql`` pairs with
``migrations/up/0001_create_users.sql``.

Each up migration is checked for these rules (:data:`RULES`):

``missing_down_migration`` (error)
    The up migration has no paired down/rollback migration, or its paired
    file is present but contains no executable SQL statements.
``orphan_down_migration`` (warning)
    A down/rollback migration has no paired up migration.  Reported once per
    down file, on line 1.
``irreversible_statement`` (error)
    The up migration runs a statement that destroys schema or data and whose
    paired down migration contains no reversible counterpart.  One finding is
    reported per statement, on the line the statement starts:

    - ``DROP TABLE x`` needs a matching ``CREATE TABLE x`` in the down file
      (a table created from the down file's ``CREATE TABLE`` restores it);
    - ``DROP VIEW x``, ``DROP TYPE x``, ``DROP INDEX x``, ``DROP SCHEMA x``,
      ``DROP DATABASE x`` need the corresponding ``CREATE ... x``;
    - ``ALTER TABLE x DROP [COLUMN] y`` and ``ALTER TABLE x DROP y`` need
      ``ALTER TABLE x ADD [COLUMN] y`` in the down file (or a ``CREATE TABLE
      x`` that defines column ``y``);
    - ``ALTER TABLE x DROP CONSTRAINT c`` needs ``ALTER TABLE x ADD CONSTRAINT
      c`` in the down file;
    - ``ALTER TABLE x RENAME TO y`` needs a ``RENAME`` on ``x`` or ``y`` in
      the down file, and ``ALTER TABLE x RENAME COLUMN a TO b`` needs a
      ``RENAME`` naming ``a`` or ``b`` on ``x``;
    - ``TRUNCATE``, ``DELETE`` without a ``WHERE`` clause and ``UPDATE``
      without a ``WHERE`` clause destroy rows outright and never have a
      structural counterpart, so they are always reported.
    - ``DROP TABLE ... CASCADE`` still matches by table name; ``CASCADE`` does
      not make the statement reversible.

    A destructive statement in the down/rollback migration itself is expected
    and is never reported.

The scanner ignores comments (``--`` line comments and ``/* ... */`` block
comments) and blanks the contents of single-quoted and dollar-quoted string
literals so they cannot trigger a rule.  Double-quoted identifiers are kept
and unquoted together with bare identifiers.  The SQL dialect understood is
PostgreSQL-flavoured DDL, with the MySQL/ANSI spellings of the same statements
accepted.

Files
-----
``files`` is a mapping of repository-relative path to file content -- the SQL
text, ``bytes``, a sequence of lines (joined with ``"\\n"``), a mapping with a
``text``/``content``/``source`` key, or ``None``/``"<file>"`` to read the file
at the key's path on disk -- or a directory path (``str`` or ``Path``) to walk
for ``.sql`` files, a single ``.sql`` file path, or an iterable of file paths
to read from disk.  An
iterable of records ``{"name": "0001.sql", "content": "..."}`` (``path``,
``file`` or ``filename`` for the name and ``text``, ``sql`` or ``source`` for
the text) is accepted too, as is a single such record mapping.  Walking a
directory skips ``.git``, ``.venv``, ``venv``, ``node_modules`` and
``__pycache__`` and never follows symlinks.  Keys are reported as POSIX paths
without a leading ``./``; an absolute key inside the current directory is
reported relative to it.  Files that are not ``.sql`` are ignored.  A wrong
type raises :class:`TypeError`.

The report is deterministic: findings are sorted by file path, then line, then
:data:`RULES` order, then message, and nothing depends on input order, the
clock or the environment.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "DOWN",
    "ERROR",
    "RULES",
    "SEVERITIES",
    "UP",
    "WARNING",
    "MigrationReversibilityReport",
    "ReversibilityFinding",
    "checkSqlMigrationReversibility",
    "check_sql_migration_reversibility",
    "classify_migration_role",
]

ERROR = "error"
WARNING = "warning"

#: Severities a finding can carry, from most to least severe.
SEVERITIES: tuple[str, ...] = (ERROR, WARNING)

#: Role of a file that carries the forward change.
UP = "up"

#: Role of a file that reverses the forward change.
DOWN = "down"

#: Rule identifiers, in the order findings on the same line are reported.
RULES: tuple[str, ...] = (
    "missing_down_migration",
    "orphan_down_migration",
    "irreversible_statement",
)

_RULE_ORDER: dict[str, int] = {rule: index for index, rule in enumerate(RULES)}

_SKIPPED_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__"})

#: Base-name suffixes that mark a down/rollback migration (after the stem).
_DOWN_SUFFIXES: tuple[str, ...] = (
    ".down.sql",
    "_down.sql",
    ".rollback.sql",
    "_rollback.sql",
    ".revert.sql",
    "_revert.sql",
)

#: Explicit up-migration suffixes; stripped to pair the file with its down side.
_UP_SUFFIXES: tuple[str, ...] = (".up.sql", "_up.sql")

#: Directory names whose files are down/rollback migrations.
_DOWN_DIRS = frozenset({"down", "rollback"})

#: Directory names whose files are up migrations.
_UP_DIRS = frozenset({"up"})

_IDENT = r'(?:"(?:[^"]|"")+"|[\w$]+)(?:\s*\.\s*(?:"(?:[^"]|"")+"|[\w$]+))*'
_FLAGS = re.IGNORECASE | re.DOTALL

_DOLLAR_TAG = re.compile(r"\$(?:[A-Za-z_]\w*)?\$")
_IDENT_PART = re.compile(r'"((?:[^"]|"")+)"|([^.\s]+)')

_DROP_TABLE = re.compile(rf"DROP\s+(?:TABLE|TABLES)\s+(?:IF\s+EXISTS\s+)?({_IDENT}(?:\s*,\s*{_IDENT})*)", _FLAGS)
_DROP_OBJECT = re.compile(
    rf"DROP\s+(VIEW|TYPE|INDEX|SCHEMA|DATABASE|SEQUENCE|MATERIALIZED\s+VIEW)\s+"
    rf"(?:CONCURRENTLY\s+)?(?:IF\s+EXISTS\s+)?({_IDENT}(?:\s*,\s*{_IDENT})*)",
    _FLAGS,
)
_CREATE_TABLE = re.compile(
    rf"CREATE\s+(?:(?:GLOBAL|LOCAL)\s+)?(?:(?:TEMP|TEMPORARY|UNLOGGED)\s+)?TABLE\s+"
    rf"(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})(.*)",
    _FLAGS,
)
_CREATE_INDEX = re.compile(
    rf"CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s+ON\b",
    _FLAGS,
)
_CREATE_OBJECT = re.compile(
    rf"CREATE\s+(?:OR\s+REPLACE\s+)?(MATERIALIZED\s+VIEW|VIEW|TYPE|SCHEMA|DATABASE|SEQUENCE)\s+"
    rf"(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})",
    _FLAGS,
)
_ALTER_TABLE = re.compile(rf"ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?({_IDENT})\s+(.*)", _FLAGS)
_TRUNCATE = re.compile(rf"TRUNCATE\s+(?:TABLE\s+)?(?:ONLY\s+)?({_IDENT}(?:\s*,\s*{_IDENT})*)", _FLAGS)
_DELETE = re.compile(rf"DELETE\s+FROM\s+(?:ONLY\s+)?({_IDENT})", _FLAGS)
_UPDATE = re.compile(rf"UPDATE\s+(?:ONLY\s+)?({_IDENT})\s+SET\b", _FLAGS)
_WHERE = re.compile(r"\bWHERE\b", _FLAGS)

_DROP_COLUMN_ACTION = re.compile(rf"DROP\s+(?!CONSTRAINT\b)(?:COLUMN\s+)?(?:IF\s+EXISTS\s+)?({_IDENT})", _FLAGS)
_DROP_CONSTRAINT_ACTION = re.compile(rf"DROP\s+CONSTRAINT\s+(?:IF\s+EXISTS\s+)?({_IDENT})", _FLAGS)
_ADD_COLUMN_ACTION = re.compile(rf"ADD\s+(?:COLUMN\s+)?(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})", _FLAGS)
_ADD_CONSTRAINT_ACTION = re.compile(rf"ADD\s+CONSTRAINT\s+({_IDENT})", _FLAGS)
_RENAME_ACTION = re.compile(r"RENAME\b", _FLAGS)
_ADD_ACTION = re.compile(r"ADD\s+(.*)", _FLAGS)

_TABLE_CONSTRAINT_PREFIX = re.compile(
    rf"(?:CONSTRAINT\s+{_IDENT}\s+)?(?:PRIMARY\s+KEY|UNIQUE|FOREIGN\s+KEY|CHECK|EXCLUDE)\b", _FLAGS
)


@dataclass(frozen=True)
class ReversibilityFinding:
    """One reversibility problem found in a migration file.

    ``file`` is the reported POSIX path of the migration, ``line`` the 1-based
    line the finding is attached to (``1`` for file-level findings), ``rule``
    one of :data:`RULES`, ``severity`` one of :data:`SEVERITIES`, and
    ``message`` a deterministic, human-readable description.  ``statement`` is
    the normalised text of the offending statement (empty for file-level
    findings).
    """

    file: str
    line: int
    rule: str
    severity: str
    message: str
    statement: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "file": self.file,
            "line": self.line,
            "rule": self.rule,
            "severity": self.severity,
            "message": self.message,
            "statement": self.statement,
        }


@dataclass(frozen=True)
class MigrationReversibilityReport:
    """Outcome of :func:`checkSqlMigrationReversibility`.

    ``pairs`` holds one ``(up_path, down_path)`` pair per up migration with a
    paired down/rollback file (``down_path`` is ``""`` when none exists),
    sorted by ``up_path``.  ``orphaned_down`` lists down/rollback files with
    no up migration, sorted.  ``findings`` holds every
    :class:`ReversibilityFinding`, sorted by file, line, rule and message.
    """

    pairs: tuple[tuple[str, str], ...]
    orphaned_down: tuple[str, ...]
    findings: tuple[ReversibilityFinding, ...]
    migrations_checked: int

    @property
    def ok(self) -> bool:
        """``True`` when no finding was reported."""
        return not self.findings

    @property
    def reversible(self) -> bool:
        """``True`` when every migration is paired and no error was reported."""
        return not any(finding.severity == ERROR for finding in self.findings)

    @property
    def errors(self) -> tuple[ReversibilityFinding, ...]:
        """Error findings, in report order."""
        return tuple(finding for finding in self.findings if finding.severity == ERROR)

    @property
    def warnings(self) -> tuple[ReversibilityFinding, ...]:
        """Warning findings, in report order."""
        return tuple(finding for finding in self.findings if finding.severity == WARNING)

    @property
    def error_count(self) -> int:
        return len(self.errors)

    @property
    def warning_count(self) -> int:
        return len(self.warnings)

    @property
    def totals(self) -> dict[str, int]:
        """Number of findings per rule, in :data:`RULES` order."""
        return {rule: sum(finding.rule == rule for finding in self.findings) for rule in RULES}

    def for_file(self, path: str) -> tuple[ReversibilityFinding, ...]:
        """Findings reported for ``path``, in report order."""
        return tuple(finding for finding in self.findings if finding.file == path)

    def rules(self) -> tuple[str, ...]:
        """Distinct rule names that fired, in report order."""
        seen: list[str] = []
        for finding in self.findings:
            if finding.rule not in seen:
                seen.append(finding.rule)
        return tuple(seen)

    def down_for(self, up_path: str) -> str | None:
        """Paired down/rollback path for ``up_path``, or ``None`` when unpaired."""
        for up, down in self.pairs:
            if up == up_path:
                return down or None
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reversible": self.reversible,
            "migrations_checked": self.migrations_checked,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "totals": self.totals,
            "pairs": [{"up": up, "down": down} for up, down in self.pairs],
            "orphaned_down": list(self.orphaned_down),
            "findings": [finding.to_dict() for finding in self.findings],
            "errors": [finding.to_dict() for finding in self.errors],
            "warnings": [finding.to_dict() for finding in self.warnings],
        }


# --------------------------------------------------------------------------- #
# SQL scanning
# --------------------------------------------------------------------------- #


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


# --------------------------------------------------------------------------- #
# Statement capability extraction
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Capability:
    """A reversible capability a statement provides or requires.

    ``kind`` is the object type (``"table"``, ``"view"``, ``"column"``,
    ``"constraint"``, ``"rename"`` ...) and ``key`` the normalised identifier
    the capability is about: the table for a ``"column"`` or ``"constraint"``
    capability, the object itself otherwise.  ``column`` names the column, the
    constraint or the rename target for those kinds.  Capabilities compare by
    value, so a ``DROP TABLE`` requirement is satisfied by a matching
    ``CREATE TABLE`` capability in the paired down migration.
    """

    kind: str
    key: str
    column: str = ""


def _object_kind(raw_kind: str) -> str:
    return " ".join(raw_kind.lower().split())


def _required_capabilities(statement: str) -> tuple[list[_Capability], bool]:
    """Return ``(capabilities, unconditional)`` for one up-migration statement.

    ``capabilities`` lists what the statement destroys and therefore what the
    paired down migration must restore.  ``unconditional`` is true for
    statements with no possible structural counterpart (row destruction).
    """
    caps: list[_Capability] = []
    unconditional = False

    match = _DROP_TABLE.match(statement)
    if match:
        for name in _split_top_level(match.group(1)):
            caps.append(_Capability("table", _ident(name)))
        return caps, False

    match = _DROP_OBJECT.match(statement)
    if match:
        kind = _object_kind(match.group(1))
        names = _split_top_level(match.group(2))
        for name in names:
            caps.append(_Capability(kind, _ident(name)))
        return caps, False

    if _TRUNCATE.match(statement):
        unconditional = True
        return caps, unconditional

    if _DELETE.match(statement) and not _WHERE.search(statement):
        unconditional = True
        return caps, unconditional

    if _UPDATE.match(statement) and not _WHERE.search(statement):
        unconditional = True
        return caps, unconditional

    match = _ALTER_TABLE.match(statement)
    if match:
        table = _ident(match.group(1))
        for action in _split_top_level(match.group(2)):
            drop_constraint = _DROP_CONSTRAINT_ACTION.match(action)
            if drop_constraint:
                caps.append(_Capability("constraint", table, _ident(drop_constraint.group(1))))
                continue
            drop_column = _DROP_COLUMN_ACTION.match(action)
            if drop_column:
                caps.append(_Capability("column", table, _ident(drop_column.group(1))))
                continue
            if _RENAME_ACTION.match(action):
                caps.append(_Capability("rename", table, _rename_target(action) or ""))
                continue
        return caps, False

    return caps, unconditional


def _rename_target(action: str) -> str | None:
    """Return the object name an ``ALTER TABLE ... RENAME`` action introduces, if any.

    ``RENAME TO new`` renames the table; ``RENAME COLUMN old TO new`` renames
    a column, which a paired ``RENAME COLUMN new TO old`` reverses.  The
    capability key stays the table name, so the target name lets either side
    of the rename satisfy the counterpart check.
    """
    table_target = re.match(rf"RENAME\s+TO\s+({_IDENT})", action, _FLAGS)
    if table_target:
        return _ident(table_target.group(1))
    column_target = re.match(rf"RENAME\s+(?:COLUMN\s+)?({_IDENT})\s+TO\s+({_IDENT})", action, _FLAGS)
    if column_target:
        return _ident(column_target.group(2))
    return None


def _provided_capabilities(statement: str) -> list[_Capability]:
    """Return the reversible capabilities a down-migration statement restores."""
    caps: list[_Capability] = []

    match = _CREATE_TABLE.match(statement)
    if match:
        table = _ident(match.group(1))
        caps.append(_Capability("table", table))
        rest = match.group(2).lstrip()
        if rest.startswith("("):
            for element in _split_top_level(_paren_body(rest) or ""):
                if _TABLE_CONSTRAINT_PREFIX.match(element) or re.match(r"(?:LIKE|INHERITS)\b", element, _FLAGS):
                    continue
                column_match = re.match(rf"({_IDENT})\s*(.*)", element, _FLAGS)
                if column_match:
                    caps.append(_Capability("column", table, _ident(column_match.group(1))))
        return caps

    match = _CREATE_INDEX.match(statement)
    if match:
        caps.append(_Capability("index", _ident(match.group(1))))
        return caps

    match = _CREATE_OBJECT.match(statement)
    if match:
        kind = _object_kind(match.group(1))
        caps.append(_Capability(kind, _ident(match.group(2))))
        return caps

    match = _ALTER_TABLE.match(statement)
    if match:
        table = _ident(match.group(1))
        for action in _split_top_level(match.group(2)):
            add_constraint = _ADD_CONSTRAINT_ACTION.match(action)
            if add_constraint:
                caps.append(_Capability("constraint", table, _ident(add_constraint.group(1))))
                continue
            if _RENAME_ACTION.match(action):
                caps.append(_Capability("rename", table, _rename_target(action) or ""))
                continue
            add = _ADD_ACTION.match(action)
            if add and not _TABLE_CONSTRAINT_PREFIX.match(add.group(1)):
                column_match = _ADD_COLUMN_ACTION.match(action)
                if column_match:
                    caps.append(_Capability("column", table, _ident(column_match.group(1))))
        return caps

    return caps


def _has_counterpart(capability: _Capability, provided: Sequence[_Capability]) -> bool:
    """Whether any provided capability reverses ``capability``."""
    for item in provided:
        if item.kind != capability.kind:
            continue
        if capability.kind == "rename":
            # A rename is reversed by a rename touching either the table before
            # or after the change, in either direction.
            if item.key in (capability.key, capability.column):
                return True
            if capability.column and item.column == capability.column:
                return True
            continue
        if item.key != capability.key:
            continue
        if capability.kind in ("column", "constraint"):
            if item.column == capability.column:
                return True
            continue
        return True
    return False


# --------------------------------------------------------------------------- #
# File classification and pairing
# --------------------------------------------------------------------------- #


def classify_migration_role(path: str) -> str:
    """Return :data:`UP` or :data:`DOWN` for the migration at ``path``.

    A file is a down/rollback migration when its base name ends in one of the
    down suffixes (``.down.sql``, ``_down.sql``, ``.rollback.sql``,
    ``_rollback.sql``, ``.revert.sql``, ``_revert.sql``) or it lives in a
    ``down`` or ``rollback`` directory.  Every other path is an up migration.
    """
    normalized = path.replace("\\", "/")
    name = normalized.rsplit("/", 1)[-1].lower()
    if any(name.endswith(suffix) for suffix in _DOWN_SUFFIXES):
        return DOWN
    parts = [part.lower() for part in normalized.split("/")[:-1]]
    if any(part in _DOWN_DIRS for part in parts):
        return DOWN
    return UP


def _strip_role_suffix(name: str) -> str:
    """Return the migration key for a base name (role suffix removed).

    ``0001_create.down.sql``, ``0001_create.up.sql`` and ``0001_create.sql``
    all reduce to ``0001_create``; a down file written as ``0001_create_up.down.sql``
    also drops the ``_up`` marker so it still pairs with ``0001_create.up.sql``.
    """
    stem = name
    lowered = stem.lower()
    for suffix in _DOWN_SUFFIXES:
        if lowered.endswith(suffix):
            stem = stem[: len(stem) - len(suffix)]
            lowered = stem.lower()
            break
    for suffix in _UP_SUFFIXES:
        if lowered.endswith(suffix):
            stem = stem[: len(stem) - len(suffix)]
            lowered = stem.lower()
            break
    else:
        # ``0001_create_up.down.sql`` leaves ``0001_create_up`` once the down
        # suffix is gone; the bare ``_up``/``.up`` marker is dropped as well.
        for marker in ("_up", ".up"):
            if lowered.endswith(marker) and len(stem) > len(marker):
                stem = stem[: len(stem) - len(marker)]
                lowered = stem.lower()
                break
    if lowered.endswith(".sql"):
        return stem[: len(stem) - len(".sql")]
    return stem


def _pair_key(path: str) -> tuple[str, str]:
    """Return ``(directory_key, migration_key)`` used to pair up and down files.

    A down file under ``down/`` or ``rollback/`` pairs with an up file in the
    sibling ``up/`` directory or directly in the parent directory, so the
    directory part is the parent of the ``down``/``rollback`` segment.
    """
    normalized = path.replace("\\", "/")
    parts = normalized.split("/")
    name = parts[-1]
    directories = parts[:-1]
    if directories and directories[-1].lower() in _DOWN_DIRS:
        directories = directories[:-1]
    elif directories and directories[-1].lower() in _UP_DIRS:
        directories = directories[:-1]
    return "/".join(directories), _strip_role_suffix(name).lower()


def _normalize_key(raw: str) -> str:
    """Return a mapping key in report form: POSIX separators, no leading ``./``."""
    path = raw.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def _report_path(raw: str) -> str:
    """Return the path reported for a file: relative to cwd for keys below it."""
    path = _normalize_key(raw)
    if os.path.isabs(path):
        try:
            rel = os.path.relpath(os.path.normpath(path), os.getcwd())
        except ValueError:
            return os.path.basename(path)
        return rel.replace("\\", "/")
    return path


def _read_regular_file(path: str) -> str | None:
    """Read ``path`` as UTF-8 text if it is a regular file (not a symlink), else ``None``."""
    if not path:
        return None
    try:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            return None
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError:
        return None
    return data.decode("utf-8", errors="replace")


def _lines_text(lines: Sequence[object]) -> str:
    parts: list[str] = []
    for line in lines:
        if not isinstance(line, str):
            raise TypeError(f"file lines must be strings, got {type(line).__name__}")
        parts.append(line)
    return "\n".join(parts)


def _file_text(key: str, source: object) -> str | None:
    """Return the text for one file mapping entry."""
    if source is None or (isinstance(source, str) and source == "<file>"):
        return _read_regular_file(key)
    if isinstance(source, str):
        return source
    if isinstance(source, (bytes, bytearray)):
        return bytes(source).decode("utf-8", errors="replace")
    if isinstance(source, Mapping):
        for field in ("text", "content", "source"):
            if field not in source:
                continue
            value = source[field]
            if value is None:
                return _read_regular_file(key)
            if isinstance(value, Mapping):
                break
            return _file_text(key, value)
        raise TypeError("file mapping needs a text-bearing 'text', 'content' or 'source' key")
    if isinstance(source, Sequence):
        return _lines_text(source)
    raise TypeError(f"file content must be text or a sequence of lines, got {type(source).__name__}")


def _walk_directory(root: Path) -> list[tuple[str, str]]:
    if root.is_symlink() or not root.is_dir():
        return []
    scanned: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in _SKIPPED_DIRS and not Path(dirpath, name).is_symlink()
        )
        for name in sorted(filenames):
            if not name.lower().endswith(".sql"):
                continue
            full = Path(dirpath, name)
            text = _read_regular_file(str(full))
            if text is not None:
                scanned.append((full.relative_to(root).as_posix(), text))
    return scanned


_RECORD_PATH_KEYS = ("name", "path", "file", "filename")
_RECORD_TEXT_KEYS = ("content", "text", "sql", "source")


def _record_file(item: Mapping[object, object]) -> tuple[str, str] | None:
    """Return ``(path, text)`` for a ``{"name": ..., "content": ...}`` record, else ``None``."""
    field = next((key for key in _RECORD_TEXT_KEYS if key in item), None)
    if field is None:
        return None
    raw_path: object = None
    for path_field in _RECORD_PATH_KEYS:
        if path_field in item:
            raw_path = item[path_field]
            break
    if not isinstance(raw_path, str):
        raise TypeError("a migration record needs a string 'name', 'path' or 'file'")
    if not raw_path.lower().endswith(".sql"):
        return None
    value = item[field]
    if value is None:
        text = _read_regular_file(raw_path)
    elif isinstance(value, str):
        text = value
    elif isinstance(value, (bytes, bytearray)):
        text = bytes(value).decode("utf-8", errors="replace")
    elif isinstance(value, Sequence):
        text = _lines_text(value)
    else:
        raise TypeError(
            f"migration record content must be text or a sequence of lines, got {type(value).__name__}"
        )
    if text is None:
        return None
    return _report_path(raw_path), text


def _iter_files(files: object) -> list[tuple[str, str]]:
    """Return ``(reported_path, text)`` pairs for every SQL file to check."""
    if isinstance(files, (str, os.PathLike)):
        raw = os.fspath(files)
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        root = Path(files)
        if root.is_dir() and not root.is_symlink():
            return _walk_directory(root)
        if raw.lower().endswith(".sql"):
            text = _read_regular_file(raw)
            return [(_report_path(raw), text)] if text is not None else []
        return _walk_directory(root)
    if isinstance(files, Mapping):
        if any(key in files for key in _RECORD_PATH_KEYS) and any(
            key in files for key in _RECORD_TEXT_KEYS
        ):
            # One migration record: ``{"name": "0001.sql", "content": "..."}``.
            record = _record_file(files)
            return [record] if record is not None else []
        pairs: list[tuple[str, str]] = []
        for raw_key, source in files.items():
            if not isinstance(raw_key, str):
                raise TypeError(f"file paths must be strings, got {type(raw_key).__name__}")
            if not raw_key.lower().endswith(".sql"):
                continue
            text = _file_text(raw_key, source)
            if text is not None:
                pairs.append((_report_path(raw_key), text))
        return pairs
    if isinstance(files, Iterable) and not isinstance(files, (bytes, bytearray)):
        paths: list[tuple[str, str]] = []
        for item in files:
            if isinstance(item, Mapping):
                record = _record_file(item)
                if record is not None:
                    paths.append(record)
                continue
            if not isinstance(item, (str, os.PathLike)):
                raise TypeError(
                    f"file paths must be strings or path-like objects, got {type(item).__name__}"
                )
            raw = os.fspath(item)
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            if not raw.lower().endswith(".sql"):
                continue
            text = _read_regular_file(raw)
            if text is not None:
                paths.append((_report_path(raw), text))
        return paths
    raise TypeError(
        f"files must be a mapping, a directory path or an iterable of paths or records, "
        f"got {type(files).__name__}"
    )


# --------------------------------------------------------------------------- #
# Checking
# --------------------------------------------------------------------------- #


def _statement_label(statement: str) -> str:
    """Return a bounded, whitespace-normalised excerpt of ``statement`` for a message."""
    return statement if len(statement) <= 120 else statement[:117] + "..."


def _check_up_migration(
    up_path: str,
    up_statements: Sequence[tuple[int, str]],
    down_path: str | None,
    down_text: str | None,
) -> list[ReversibilityFinding]:
    findings: list[ReversibilityFinding] = []
    down_statements = _split_statements(down_text) if down_text is not None else []

    if down_path is None:
        findings.append(
            ReversibilityFinding(
                up_path,
                1,
                "missing_down_migration",
                ERROR,
                f"{up_path} has no paired down/rollback migration",
            )
        )
    elif not down_statements:
        findings.append(
            ReversibilityFinding(
                up_path,
                1,
                "missing_down_migration",
                ERROR,
                f"paired down/rollback migration {down_path} contains no SQL statements",
            )
        )

    provided: list[_Capability] = []
    for _, down_statement in down_statements:
        provided.extend(_provided_capabilities(down_statement))

    for line, statement in up_statements:
        caps, unconditional = _required_capabilities(statement)
        if unconditional:
            findings.append(
                ReversibilityFinding(
                    up_path,
                    line,
                    "irreversible_statement",
                    ERROR,
                    f"irreversible statement without a reversible counterpart: {_statement_label(statement)}",
                    statement,
                )
            )
            continue
        for capability in caps:
            if _has_counterpart(capability, provided):
                continue
            findings.append(
                ReversibilityFinding(
                    up_path,
                    line,
                    "irreversible_statement",
                    ERROR,
                    _irreversible_message(capability, statement),
                    statement,
                )
            )
    return findings


def _bounded(text: str, limit: int = 120) -> str:
    """Return ``text`` bounded to ``limit`` characters, marking truncation with ``...``."""
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _irreversible_message(capability: _Capability, statement: str) -> str:
    key = _bounded(capability.key)
    if capability.kind == "column":
        detail = f"drop of column {key}.{_bounded(capability.column)}"
    elif capability.kind == "constraint":
        detail = f"drop of constraint {_bounded(capability.column)} on {key}"
    elif capability.kind == "rename":
        detail = f"rename of {key}"
    else:
        detail = f"drop of {capability.kind} {key}"
    return f"irreversible statement without a reversible counterpart ({detail}): {_statement_label(statement)}"


def _sort_key(finding: ReversibilityFinding) -> tuple[object, ...]:
    return (finding.file, finding.line, _RULE_ORDER[finding.rule], finding.message, finding.statement)


def checkSqlMigrationReversibility(files: object) -> MigrationReversibilityReport:
    """Check SQL migration ``files`` for down/rollback pairs and irreversible statements.

    Args:
        files: A mapping of repository-relative path to file text (``str``,
            ``bytes``, a sequence of lines, a mapping with a
            ``text``/``content``/``source`` key, or ``None``/``"<file>"`` to
            read the key's path on disk), a directory path to walk for
            ``.sql`` files, or an iterable of ``.sql`` file paths.  Paths that
            do not end in ``.sql`` are ignored.

    Returns:
        A :class:`MigrationReversibilityReport` whose findings are sorted by
        file, line, :data:`RULES` order and message.

    Raises:
        TypeError: When ``files`` has the wrong shape, a mapping key is not a
            string, or file content has an unsupported type.
    """
    entries = _iter_files(files)
    by_path: dict[str, str] = {}
    for path, text in entries:
        by_path.setdefault(path, text)

    up_files: list[tuple[tuple[str, str], str]] = []
    down_files: dict[tuple[str, str], str] = {}
    for path in sorted(by_path):
        role = classify_migration_role(path)
        key = _pair_key(path)
        if role == DOWN:
            down_files.setdefault(key, path)
        else:
            up_files.append((key, path))

    pairs: list[tuple[str, str]] = []
    findings: list[ReversibilityFinding] = []
    paired_down: set[str] = set()

    for key, up_path in sorted(up_files, key=lambda item: item[1]):
        down_path = down_files.get(key)
        down_text = by_path.get(down_path) if down_path is not None else None
        if down_path is not None:
            paired_down.add(down_path)
        pairs.append((up_path, down_path or ""))
        findings.extend(
            _check_up_migration(up_path, _split_statements(by_path[up_path]), down_path, down_text)
        )

    orphaned = sorted(path for path in down_files.values() if path not in paired_down)
    for down_path in orphaned:
        findings.append(
            ReversibilityFinding(
                down_path,
                1,
                "orphan_down_migration",
                WARNING,
                f"{down_path} has no paired up migration",
            )
        )

    findings.sort(key=_sort_key)
    return MigrationReversibilityReport(
        pairs=tuple(sorted(pairs)),
        orphaned_down=tuple(orphaned),
        findings=tuple(findings),
        migrations_checked=len(by_path),
    )


# Snake-case alias for call sites that do not use the advertised camelCase name.
check_sql_migration_reversibility = checkSqlMigrationReversibility
