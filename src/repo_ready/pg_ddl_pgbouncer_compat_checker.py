"""Audit SQL scripts and connection strings for PgBouncer transaction pooling.

Pure standard library and purely static: nothing is executed or connected to.
It works the same for a public repo or a private repo, and its output is
suitable as evidence for Graded work.

In transaction pooling a server connection is only held for one transaction, so
state that lives on a session leaks to other clients or disappears.
:func:`check_pgbouncer_compat` reports the rules in :data:`RULES`:

SQL scripts
    ``session_set`` (``SET``/``RESET``/``set_config(..., false)``; ``SET LOCAL``,
    ``SET TRANSACTION`` and ``SET CONSTRAINTS`` are fine), ``sql_prepared``
    (``PREPARE``, ``EXECUTE``, ``DEALLOCATE``; not ``PREPARE TRANSACTION``),
    ``listen``, ``advisory_lock`` (session-level only), ``temp_object``
    (temporary objects without ``ON COMMIT DROP``), ``holdable_cursor``,
    ``load``, ``discard`` and ``unterminated_sql``.

Connection strings (URL, ``jdbc:`` URL, libpq ``key=value`` or ``Key=Value;``)
    ``startup_options``, ``session_parameter`` and
    ``protocol_prepared_statements``.  The last one is suppressed when
    ``max_prepared_statements`` is above zero, mirroring PgBouncer 1.21+
    support for protocol-level prepared statements.  SQL-level ``PREPARE`` is
    reported regardless.

Connection strings are never copied into findings, so credentials do not leak.

Limitations: quoted bodies (``DO`` blocks, functions) are not inspected, and
psql backslash commands are ignored.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlsplit

__all__ = [
    "ERROR",
    "RULES",
    "WARNING",
    "CompatFinding",
    "CompatReport",
    "audit_connection_string",
    "audit_sql",
    "check_pgbouncer_compat",
]

ERROR = "error"
WARNING = "warning"

#: Rule identifiers, in the order findings on the same line are reported.
RULES: tuple[str, ...] = (
    "session_set",
    "sql_prepared",
    "listen",
    "advisory_lock",
    "temp_object",
    "holdable_cursor",
    "load",
    "discard",
    "unterminated_sql",
    "startup_options",
    "session_parameter",
    "protocol_prepared_statements",
)

_ADVICE = {
    "session_set": "session setting outlives the transaction; use SET LOCAL inside a transaction",
    "sql_prepared": "SQL-level prepared statements are tied to one server session",
    "listen": "LISTEN registrations need a dedicated session-pooled or direct connection",
    "advisory_lock": "session-level advisory lock; use the pg_advisory_xact_lock family",
    "temp_object": "temporary object outlives the transaction; create it with ON COMMIT DROP",
    "holdable_cursor": "WITH HOLD cursor outlives the transaction",
    "load": "LOAD changes only the current server session",
    "discard": "DISCARD acts on whichever server session is currently assigned",
    "unterminated_sql": "unterminated quote or comment; the rest of the script was not audited",
    "startup_options": "startup 'options' may be rejected or ignored by PgBouncer",
    "session_parameter": "session parameter at startup is not tracked by PgBouncer by default",
    "protocol_prepared_statements": (
        "driver may use named prepared statements; disable them or enable max_prepared_statements"
    ),
}

_WARNING_RULES = frozenset({"discard", "protocol_prepared_statements"})

_DOLLAR_TAG = re.compile(r"\$(?:[^\W\d]\w*)?\$")

_TEMP = r"(?:(?:GLOBAL|LOCAL)\s+)?(?:TEMP|TEMPORARY)\b"

#: ``(rule, pattern)`` pairs anchored at the start of a masked statement.
_LEADING: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (rule, re.compile(pattern, re.IGNORECASE))
    for rule, pattern in (
        ("session_set", r"SET\b(?!\s+(?:LOCAL|TRANSACTION|CONSTRAINTS)\b)"),
        ("session_set", r"RESET\b"),
        ("sql_prepared", r"PREPARE\b(?!\s+TRANSACTION\b)"),
        ("sql_prepared", r"(?:EXECUTE|DEALLOCATE)\b"),
        ("listen", r"(?:LISTEN|UNLISTEN)\b"),
        ("load", r"LOAD\b"),
        ("discard", r"DISCARD\b"),
    )
)

_CREATE_TEMP = re.compile(
    rf"CREATE\s+(?:OR\s+REPLACE\s+)?{_TEMP}\s+(?:RECURSIVE\s+)?(?:TABLE|SEQUENCE|VIEW)\b", re.IGNORECASE
)
_SELECT_INTO_TEMP = re.compile(rf"(?:SELECT|WITH)\b.*?\bINTO\s+{_TEMP}", re.IGNORECASE)
_ON_COMMIT_DROP = re.compile(r"\bON\s+COMMIT\s+DROP\b", re.IGNORECASE)
_HOLD_CURSOR = re.compile(r"DECLARE\b.*?\bWITH\s+HOLD\b", re.IGNORECASE)
_ADVISORY = re.compile(
    r"\bpg_(?:(?:try_)?advisory_lock(?:_shared)?|advisory_unlock(?:_shared|_all)?)\b\"?\s*\(", re.IGNORECASE
)
_SET_CONFIG = re.compile(r"\bset_config\b\"?\s*\(", re.IGNORECASE)

#: Normalised connection parameters that set untracked session state.
_SESSION_PARAMETERS = frozenset(
    {
        "currentschema",
        "default_transaction_isolation",
        "default_transaction_read_only",
        "idle_in_transaction_session_timeout",
        "lock_timeout",
        "role",
        "search_path",
        "searchpath",
        "statement_timeout",
    }
)

_DSN_PAIR = re.compile(r"\s*([A-Za-z_]\w*)\s*=\s*('(?:\\.|[^'\\])*'|(?!')(?:\\.|[^\s\\])*)(?=\s|$)")
_SEMICOLON_FORM = re.compile(r"\s*[A-Za-z][A-Za-z ]*=[^;=\s]*\s*;")


@dataclass(frozen=True)
class CompatFinding:
    """One incompatibility.

    ``source`` is the script or connection name, ``line`` the 1-based line in a
    script (``0`` for connection strings) and ``detail`` the masked statement
    excerpt or the parameter name.
    """

    source: str
    line: int
    rule: str
    severity: str
    message: str
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "line": self.line,
            "rule": self.rule,
            "severity": self.severity,
            "message": self.message,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CompatReport:
    """Deterministic result of an audit."""

    findings: tuple[CompatFinding, ...]
    scripts_checked: int = 0
    connections_checked: int = 0

    @property
    def compatible(self) -> bool:
        """``True`` when no error-severity finding was reported."""
        return not any(finding.severity == ERROR for finding in self.findings)

    def to_dict(self) -> dict[str, object]:
        return {
            "compatible": self.compatible,
            "scripts_checked": self.scripts_checked,
            "connections_checked": self.connections_checked,
            "findings": [finding.to_dict() for finding in self.findings],
        }

    def render_text(self) -> str:
        """Plain-text report signed by The Ormas team."""
        lines = [
            f"PgBouncer transaction pooling: {'compatible' if self.compatible else 'incompatible'}",
            f"scripts: {self.scripts_checked}, connection strings: {self.connections_checked}",
        ]
        for item in self.findings:
            where = f"{item.source}:{item.line}" if item.line else item.source
            lines.append(f"[{item.severity}] {where} {item.rule}: {item.message} ({item.detail})")
        lines.append("-- The Ormas team")
        return "\n".join(lines) + "\n"


def _finding(source: str, line: int, rule: str, detail: str) -> CompatFinding:
    severity = WARNING if rule in _WARNING_RULES else ERROR
    return CompatFinding(source, line, rule, severity, _ADVICE[rule], detail)


def _sorted(findings: list[CompatFinding]) -> tuple[CompatFinding, ...]:
    return tuple(
        sorted(set(findings), key=lambda f: (f.source, f.line, RULES.index(f.rule), f.detail))
    )


def _quote_end(text: str, start: int, escapes: bool) -> int:
    """Index just past the quote closing the one at ``start``, or ``-1``."""
    quote = text[start]
    i = start + 1
    while i < len(text):
        if escapes and text[i] == "\\":
            i += 2
        elif text[i] != quote:
            i += 1
        elif text.startswith(quote, i + 1):
            i += 2
        else:
            return i + 1
    return -1


def _comment_end(text: str, start: int) -> int:
    """Index just past the (possibly nested) block comment at ``start``, or ``-1``."""
    depth = 0
    for match in re.compile(r"/\*|\*/").finditer(text, start):
        depth += 1 if match.group() == "/*" else -1
        if depth == 0:
            return match.end()
    return -1


def _statements(text: str) -> tuple[list[tuple[int, str]], int | None]:
    """Split SQL into ``(line, masked_statement)`` pairs.

    Comments become spaces and string literals become ``''``.  The second value
    is the line of an unterminated quote or comment, or ``None``.
    """
    result: list[tuple[int, str]] = []
    parts: list[str] = []
    start_line = 0
    line = 1
    i = 0

    def flush() -> None:
        nonlocal start_line
        statement = " ".join("".join(parts).split())
        if statement:
            result.append((start_line, statement))
        parts.clear()
        start_line = 0

    while i < len(text):
        char = text[i]
        end = i + 1
        piece = char
        if text.startswith("--", i) or (char == "\\" and not start_line):
            newline = text.find("\n", i)
            end = len(text) if newline == -1 else newline
            piece = " "
        elif text.startswith("/*", i):
            end = _comment_end(text, i)
            piece = " "
        elif char in "'\"":
            escapes = (
                char == "'"
                and text[max(i - 1, 0) : i] in ("e", "E")
                and not (i > 1 and (text[i - 2].isalnum() or text[i - 2] == "_"))
            )
            end = _quote_end(text, i, escapes)
            piece = "''" if char == "'" else text[i:end]
        elif char == "$" and not (i and (text[i - 1].isalnum() or text[i - 1] in "_$")):
            tag = _DOLLAR_TAG.match(text, i)
            if tag:
                close = text.find(tag.group(), tag.end())
                end = -1 if close == -1 else close + len(tag.group())
                piece = "''"
        elif char == ";":
            flush()
            i = end
            continue

        if end == -1:
            start_line = start_line or line
            flush()
            return result, line
        if not start_line and not piece.isspace():
            start_line = line
        parts.append(piece)
        line += text.count("\n", i, end)
        i = end
    flush()
    return result, None


def _call_arguments(statement: str, start: int) -> list[str]:
    """Top-level arguments of the call whose ``(`` ends just before ``start``."""
    arguments: list[str] = []
    depth = 0
    last = start
    for i in range(start, len(statement)):
        char = statement[i]
        if char == "(":
            depth += 1
        elif char == ")":
            if depth == 0:
                arguments.append(statement[last:i].strip())
                break
            depth -= 1
        elif char == "," and depth == 0:
            arguments.append(statement[last:i].strip())
            last = i + 1
    return arguments


def _statement_rules(statement: str) -> list[str]:
    rules = [rule for rule, pattern in _LEADING if pattern.match(statement)]
    temp = _CREATE_TEMP.match(statement) or _SELECT_INTO_TEMP.match(statement)
    if temp and not _ON_COMMIT_DROP.search(statement):
        rules.append("temp_object")
    if _HOLD_CURSOR.match(statement):
        rules.append("holdable_cursor")
    if _ADVISORY.search(statement):
        rules.append("advisory_lock")
    for match in _SET_CONFIG.finditer(statement):
        arguments = _call_arguments(statement, match.end())
        # Only a literal ``true`` third argument proves the setting is local.
        if len(arguments) != 3 or arguments[2].lower() not in ("true", "true::boolean"):
            rules.append("session_set")
    return rules


def audit_sql(text: str, source: str = "<sql>") -> tuple[CompatFinding, ...]:
    """Audit one SQL script and return its sorted findings."""
    if not isinstance(text, str):
        raise TypeError(f"SQL text must be a string, got {type(text).__name__}")
    statements, unterminated = _statements(text.removeprefix("\ufeff"))
    findings = [
        _finding(source, line, rule, statement if len(statement) <= 120 else statement[:117] + "...")
        for line, statement in statements
        for rule in _statement_rules(statement)
    ]
    if unterminated is not None:
        findings.append(_finding(source, unterminated, "unterminated_sql", "end of script"))
    return _sorted(findings)


def _parse_connection(value: str, source: str) -> tuple[str, list[tuple[str, str]]]:
    """Return ``(scheme, parameters)``; errors never echo the string."""
    text = value.strip()
    if not text:
        raise ValueError(f"{source}: connection string is empty")
    url = re.match(r"(?:jdbc:)?[A-Za-z][\w+.-]*://", text)
    if url:
        try:
            parsed = urlsplit(text.removeprefix("jdbc:"))
        except ValueError:
            raise ValueError(f"{source}: malformed connection URL") from None
        if parsed.fragment:
            raise ValueError(f"{source}: unexpected '#' in connection URL; percent-encode it")
        scheme = url.group()[:-3].lower()
        pairs = parse_qsl(parsed.query, keep_blank_values=True)
    elif _SEMICOLON_FORM.match(text):
        scheme = ""
        pairs = []
        for segment in filter(str.strip, text.split(";")):
            key, separator, item = segment.partition("=")
            if not separator:
                raise ValueError(f"{source}: malformed key=value; connection string")
            pairs.append((key, item))
    else:
        scheme = ""
        pairs = []
        position = 0
        while position < len(text):
            match = _DSN_PAIR.match(text, position)
            if not match:
                raise ValueError(f"{source}: not a recognised connection string")
            key, item = match.groups()
            if item.startswith("'"):
                item = item[1:-1]
            pairs.append((key, re.sub(r"\\(.)", r"\1", item)))
            position = match.end()
    return scheme, [("".join(key.split()).lower(), item.strip()) for key, item in pairs]


def _prepares(key: str, value: str) -> bool:
    """Whether ``key=value`` leaves named prepared statements enabled."""
    if key in ("preparethreshold", "statement_cache_size", "prepared_statement_cache_size"):
        return value != "0"
    if key == "prepare_threshold":
        return value.lower() not in ("", "none", "null")
    if key in ("maxautoprepare", "max_auto_prepare"):
        return value != "0"
    return False


def _check_limit(max_prepared_statements: int) -> None:
    if isinstance(max_prepared_statements, bool) or not isinstance(max_prepared_statements, int):
        raise TypeError("max_prepared_statements must be an integer")
    if max_prepared_statements < 0:
        raise ValueError("max_prepared_statements must not be negative")


def audit_connection_string(
    value: str, source: str = "<connection>", *, max_prepared_statements: int = 0
) -> tuple[CompatFinding, ...]:
    """Audit one connection string.

    Raises :class:`ValueError` when the string cannot be parsed.
    """
    if not isinstance(value, str):
        raise TypeError(f"connection string must be a string, got {type(value).__name__}")
    _check_limit(max_prepared_statements)
    scheme, pairs = _parse_connection(value, source)
    keys = {key for key, _ in pairs}
    findings: list[CompatFinding] = []
    for key, item in pairs:
        if key == "options" and item:
            findings.append(_finding(source, 0, "startup_options", key))
        elif key in _SESSION_PARAMETERS and item:
            findings.append(_finding(source, 0, "session_parameter", key))

    simple_mode = any(key == "preferquerymode" and item.lower() == "simple" for key, item in pairs)
    if max_prepared_statements == 0 and not simple_mode:
        findings.extend(
            _finding(source, 0, "protocol_prepared_statements", key)
            for key, item in pairs
            if _prepares(key, item)
        )
        # These drivers prepare statements unless explicitly told not to.
        if scheme == "jdbc:postgresql" and "preparethreshold" not in keys:
            findings.append(_finding(source, 0, "protocol_prepared_statements", "preparethreshold unset"))
        if scheme.endswith("+asyncpg") and not keys & {"statement_cache_size", "prepared_statement_cache_size"}:
            findings.append(_finding(source, 0, "protocol_prepared_statements", "statement_cache_size unset"))
    return _sorted(findings)


def _read_script(name: str, value: object) -> str:
    if isinstance(value, os.PathLike):
        try:
            with open(value, "rb") as handle:
                value = handle.read()
        except OSError:
            raise ValueError(f"{name}: SQL script could not be read") from None
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"{name}: SQL script is not valid UTF-8") from None
    if not isinstance(value, str):
        raise TypeError(f"{name}: SQL script must be text, bytes or a path, got {type(value).__name__}")
    return value


def check_pgbouncer_compat(
    scripts: Mapping[str, str | bytes | os.PathLike[str]] | None = None,
    connection_strings: Mapping[str, str] | Sequence[str] | None = None,
    *,
    max_prepared_statements: int = 0,
) -> CompatReport:
    """Audit SQL scripts and connection strings together.

    ``scripts`` maps a name to SQL text, UTF-8 bytes or a path object to read.
    ``connection_strings`` is a name mapping or a sequence (named
    ``connection[N]``).  Invalid shapes raise :class:`TypeError`; unreadable or
    unparseable input raises :class:`ValueError`.
    """
    _check_limit(max_prepared_statements)
    scripts = {} if scripts is None else scripts
    if not isinstance(scripts, Mapping):
        raise TypeError("scripts must be a mapping of name to SQL")
    if connection_strings is None:
        connections: Mapping[str, str] = {}
    elif isinstance(connection_strings, Mapping):
        connections = connection_strings
    elif isinstance(connection_strings, Sequence) and not isinstance(connection_strings, (str, bytes)):
        connections = {f"connection[{index}]": item for index, item in enumerate(connection_strings)}
    else:
        raise TypeError("connection_strings must be a mapping or a sequence of strings")
    if not all(isinstance(name, str) for name in (*scripts, *connections)):
        raise TypeError("script and connection names must be strings")

    findings: list[CompatFinding] = []
    for name in sorted(scripts):
        findings.extend(audit_sql(_read_script(name, scripts[name]), name))
    for name in sorted(connections):
        findings.extend(
            audit_connection_string(
                connections[name], name, max_prepared_statements=max_prepared_statements
            )
        )
    return CompatReport(_sorted(findings), len(scripts), len(connections))
