"""Check that SQLite lifecycle triggers have PostgreSQL counterparts.

A public repo that ships both a SQLite schema and a PostgreSQL schema has to
keep their trigger definitions in step.  :func:`check_trigger_parity` reads
the ``CREATE TRIGGER`` statements of both dialects and verifies that every
required SQLite trigger has a PostgreSQL trigger with the same name on the
same target table.

Parsing
-------
Comments (``--`` and ``/* */``) and string literals (``'...'`` plus
PostgreSQL ``E'...'`` and dollar-quoted bodies) are ignored, so trigger text
inside a function body or a comment is never mistaken for a definition.
Identifiers may be bare or quoted (``"x"`` in both dialects, plus ```x``` and
``[x]`` in SQLite).  Names and tables are compared case-insensitively, and a
schema qualifier on the table (``main.users``, ``public.users``) is dropped.

Issues
------
``unterminated``
    A comment, string literal or quoted identifier never closes.
``unparsable_trigger``
    A ``CREATE TRIGGER`` statement whose header (name, timing, events and
    ``ON`` table) cannot be read.
``duplicate_trigger``
    A SQLite trigger name is defined more than once.
``missing_required``
    A name in ``required`` has no SQLite trigger definition.
``missing_in_postgres``
    A required SQLite trigger has no PostgreSQL trigger with the same name.
``table_mismatch``
    The PostgreSQL trigger exists but on a different table.

Every issue is a dict with ``source`` (``"sqlite"`` or ``"postgres"``),
``kind``, ``trigger`` (normalised name or ``None``), 1-based ``line`` (or
``None`` when no position applies) and ``message``.

Only the Python standard library is used; results are fully deterministic.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["check_trigger_parity"]

_IDENT = r'(?:"(?:[^"]|"")+"|`(?:[^`]|``)+`|\[[^\]]+\]|[A-Za-z_][\w$]*)'
_QUALIFIED = rf"{_IDENT}(?:\s*\.\s*{_IDENT})?"
_EVENT = rf"(?:INSERT|DELETE|TRUNCATE|UPDATE(?:\s+OF\s+{_IDENT}(?:\s*,\s*{_IDENT})*)?)"

_IDENT_RE = re.compile(_IDENT)
_CREATE_TRIGGER_RE = re.compile(
    r"\bCREATE\s+(?:(?:OR\s+REPLACE|TEMP|TEMPORARY|CONSTRAINT)\s+)*TRIGGER\b", re.IGNORECASE
)
_SQLITE_HEAD_RE = re.compile(
    r"CREATE\s+(?:TEMP(?:ORARY)?\s+)?TRIGGER\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    rf"(?P<name>{_QUALIFIED})\s+(?:(?:BEFORE|AFTER|INSTEAD\s+OF)\s+)?"
    rf"(?:INSERT|DELETE|UPDATE(?:\s+OF\s+{_IDENT}(?:\s*,\s*{_IDENT})*)?)\s+"
    rf"ON\s+(?P<table>{_QUALIFIED})",
    re.IGNORECASE,
)
_POSTGRES_HEAD_RE = re.compile(
    r"CREATE\s+(?:OR\s+REPLACE\s+)?(?:CONSTRAINT\s+)?TRIGGER\s+"
    rf"(?P<name>{_IDENT})\s+(?:BEFORE|AFTER|INSTEAD\s+OF)\s+"
    rf"{_EVENT}(?:\s+OR\s+{_EVENT})*\s+ON\s+(?:ONLY\s+)?(?P<table>{_QUALIFIED})",
    re.IGNORECASE,
)
_DOLLAR_TAG_RE = re.compile(r"\$(?:[A-Za-z_]\w*)?\$")


@dataclass(frozen=True)
class _Trigger:
    """A parsed trigger header: normalised name and table, 1-based line."""

    name: str
    table: str
    line: int


def _issue(source: str, kind: str, trigger: str | None, line: int | None, message: str) -> dict:
    return {"source": source, "kind": kind, "trigger": trigger, "line": line, "message": message}


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _quote_end(text: str, start: int, close: str, backslash: bool = False) -> int | None:
    """Return the index just past the quote opened at ``start``, or ``None``."""
    index = start + 1
    while index < len(text):
        char = text[index]
        if backslash and char == "\\":
            index += 2
            continue
        if char == close:
            if close != "]" and text.startswith(close, index + 1):
                index += 2
                continue
            return index + 1
        index += 1
    return None


def _mask(text: str, dialect: str) -> tuple[str, int | None]:
    """Blank out comments and string literals, keeping offsets and newlines.

    Returns the masked text and the offset of an unterminated construct, if
    any; everything from that offset onwards is blanked.
    """
    chars = list(text)

    def blank(start: int, end: int) -> None:
        for position in range(start, end):
            if chars[position] != "\n":
                chars[position] = " "

    closers = {'"': '"'}
    if dialect == "sqlite":
        closers.update({"`": "`", "[": "]"})

    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        end: int | None
        if text.startswith("--", index):
            newline = text.find("\n", index)
            end = length if newline == -1 else newline
            blank(index, end)
        elif text.startswith("/*", index):
            close = text.find("*/", index + 2)
            end = None if close == -1 else close + 2
            blank(index, length if end is None else end)
        elif char == "'":
            escaped = dialect == "postgres" and index > 0 and text[index - 1] in "Ee"
            end = _quote_end(text, index, "'", backslash=escaped)
            blank(index, length if end is None else end)
        elif char in closers:
            end = _quote_end(text, index, closers[char])
        elif (
            char == "$"
            and dialect == "postgres"
            and not (index and (text[index - 1].isalnum() or text[index - 1] in "_$"))
            and (tag := _DOLLAR_TAG_RE.match(text, index))
        ):
            close = text.find(tag.group(), tag.end())
            end = None if close == -1 else close + len(tag.group())
            blank(index, length if end is None else end)
        else:
            index += 1
            continue
        if end is None:
            return "".join(chars), index
        index = end
    return "".join(chars), None


def _normalize(identifier: str) -> str:
    """Unquote one identifier (or the last part of a qualified one) and casefold it."""
    last = _IDENT_RE.findall(identifier)[-1]
    if last[0] == '"':
        last = last[1:-1].replace('""', '"')
    elif last[0] == "`":
        last = last[1:-1].replace("``", "`")
    elif last[0] == "[":
        last = last[1:-1]
    return last.casefold()


def _parse(text: str, dialect: str, head: re.Pattern[str]) -> tuple[list[_Trigger], list[dict]]:
    """Return the trigger headers found in ``text`` and any parse issues."""
    masked, unterminated = _mask(text, dialect)
    issues = []
    if unterminated is not None:
        line = _line_of(text, unterminated)
        message = "unterminated comment, string literal or quoted identifier"
        issues.append(_issue(dialect, "unterminated", None, line, message))

    triggers = []
    for keyword in _CREATE_TRIGGER_RE.finditer(masked):
        line = _line_of(text, keyword.start())
        match = head.match(masked, keyword.start())
        if match is None:
            message = "CREATE TRIGGER header could not be parsed"
            issues.append(_issue(dialect, "unparsable_trigger", None, line, message))
            continue
        triggers.append(_Trigger(_normalize(match["name"]), _normalize(match["table"]), line))
    return triggers, issues


def _required_names(required: Iterable[str]) -> set[str]:
    if isinstance(required, (str, bytes)):
        raise TypeError("required must be an iterable of names, not a single string")
    names = set()
    for name in required:
        if not isinstance(name, str):
            raise TypeError(f"required names must be str, got {type(name).__name__}")
        stripped = name.strip()
        if not stripped:
            raise ValueError("required names must not be empty")
        names.add(_normalize(stripped) if _IDENT_RE.fullmatch(stripped) else stripped.casefold())
    return names


def check_trigger_parity(
    sqlite_sql: str, postgres_sql: str, required: Iterable[str] | None = None
) -> dict:
    """Verify every required SQLite trigger has a matching PostgreSQL trigger.

    Args:
        sqlite_sql: SQLite schema text containing ``CREATE TRIGGER`` statements.
        postgres_sql: PostgreSQL schema text containing ``CREATE TRIGGER``
            statements.
        required: Trigger names that must have parity.  ``None`` (the
            default) requires every trigger defined in ``sqlite_sql``.  A bare
            string or a non-``str`` name raises ``TypeError``; a blank name
            raises ``ValueError``.

    Returns:
        A dict with ``sqlite_triggers`` and ``postgres_triggers`` (lists of
        ``{"name", "table", "line"}`` sorted by name, table and line),
        ``checked`` (sorted required names), ``issues`` (sorted issue dicts as
        described in the module docstring) and ``ok`` (true when there are no
        issues).
    """
    if not isinstance(sqlite_sql, str):
        raise TypeError(f"sqlite_sql must be str, got {type(sqlite_sql).__name__}")
    if not isinstance(postgres_sql, str):
        raise TypeError(f"postgres_sql must be str, got {type(postgres_sql).__name__}")
    required_names = None if required is None else _required_names(required)

    sqlite_triggers, issues = _parse(sqlite_sql, "sqlite", _SQLITE_HEAD_RE)
    postgres_triggers, postgres_issues = _parse(postgres_sql, "postgres", _POSTGRES_HEAD_RE)
    issues.extend(postgres_issues)

    sqlite_by_name: dict[str, _Trigger] = {}
    for trigger in sqlite_triggers:
        if trigger.name in sqlite_by_name:
            first = sqlite_by_name[trigger.name].line
            message = f"trigger {trigger.name!r} is already defined on line {first}"
            issues.append(_issue("sqlite", "duplicate_trigger", trigger.name, trigger.line, message))
        else:
            sqlite_by_name[trigger.name] = trigger

    postgres_tables: dict[str, set[str]] = {}
    for trigger in postgres_triggers:
        postgres_tables.setdefault(trigger.name, set()).add(trigger.table)

    checked = sorted(sqlite_by_name if required_names is None else required_names)
    for name in checked:
        sqlite_trigger = sqlite_by_name.get(name)
        if sqlite_trigger is None:
            message = f"required trigger {name!r} is not defined in the SQLite schema"
            issues.append(_issue("sqlite", "missing_required", name, None, message))
            continue
        tables = postgres_tables.get(name)
        if tables is None:
            message = f"trigger {name!r} on {sqlite_trigger.table!r} has no PostgreSQL counterpart"
            issues.append(_issue("sqlite", "missing_in_postgres", name, sqlite_trigger.line, message))
        elif sqlite_trigger.table not in tables:
            found = ", ".join(repr(table) for table in sorted(tables))
            message = (
                f"trigger {name!r} targets {sqlite_trigger.table!r} in SQLite "
                f"but {found} in PostgreSQL"
            )
            issues.append(_issue("sqlite", "table_mismatch", name, sqlite_trigger.line, message))

    issues.sort(
        key=lambda issue: (
            issue["source"],
            issue["line"] or 0,
            issue["kind"],
            issue["trigger"] or "",
        )
    )
    return {
        "sqlite_triggers": _as_dicts(sqlite_triggers),
        "postgres_triggers": _as_dicts(postgres_triggers),
        "checked": checked,
        "issues": issues,
        "ok": not issues,
    }


def _as_dicts(triggers: list[_Trigger]) -> list[dict]:
    ordered = sorted(triggers, key=lambda trigger: (trigger.name, trigger.table, trigger.line))
    return [{"name": t.name, "table": t.table, "line": t.line} for t in ordered]
