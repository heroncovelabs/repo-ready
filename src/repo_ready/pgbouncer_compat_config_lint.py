"""Lint database client settings for PgBouncer transaction-pooling compatibility.

Under PgBouncer ``pool_mode = transaction`` a server connection is only owned
by a client for the length of one transaction, so anything that depends on
session state silently leaks to, or is lost from, other clients.
:func:`lint_pgbouncer_compat` takes the client connection settings (for
example the keyword arguments passed to ``psycopg.connect``) and, optionally,
the SQL statements the application runs, and reports:

- ``autocommit_disabled`` (error): ``autocommit`` is missing or ``False``, so
  an implicit transaction pins a server connection until commit;
- ``autocommit_invalid`` (error): ``autocommit`` is not a boolean;
- ``prepare_threshold_enabled`` (error): ``prepare_threshold`` is missing (the
  driver default prepares statements) or set to an integer, so server-side
  prepared statements end up on the wrong server connection;
- ``prepare_threshold_invalid`` (error): ``prepare_threshold`` is neither
  ``None`` nor an integer;
- ``session_set`` (error): a ``SET`` or ``SET SESSION`` statement changes a
  session setting. ``SET LOCAL``, ``SET TRANSACTION``, ``SET CONSTRAINTS`` and
  ``SET SESSION CHARACTERISTICS`` are not session settings and are allowed;
- ``session_listen`` (error): a ``LISTEN`` statement registers a session-level
  notification channel.

Each statement string may hold several ``;``-separated statements; ``--`` and
``/* */`` comments and quoted text are ignored when looking for them. Only the
Python standard library is used and findings are reported in a fixed order,
so results are fully deterministic. Suitable for both public repo and private
repo checks.

The Ormas team
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass

__all__ = ["RULES", "PgBouncerCompatFinding", "lint_pgbouncer_compat", "split_statements"]

ERROR = "error"

# Rule identifiers in the order their checks run.
RULES = (
    "autocommit_invalid",
    "autocommit_disabled",
    "prepare_threshold_invalid",
    "prepare_threshold_enabled",
    "session_set",
    "session_listen",
)

# Second keywords after ``SET`` that do not change a session-level setting.
_SAFE_SET_KEYWORDS = frozenset({"local", "transaction", "constraints"})


@dataclass(frozen=True)
class PgBouncerCompatFinding:
    """One incompatibility: ``location`` is ``config.<key>`` or ``statements[<index>]``."""

    location: str
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def split_statements(sql: str) -> list[str]:
    """Split ``sql`` on ``;`` into statements with comments removed.

    Semicolons inside single-quoted strings, double-quoted identifiers and
    comments do not split. Empty statements are dropped.
    """
    statements: list[str] = []
    current: list[str] = []
    index = 0
    length = len(sql)
    while index < length:
        char = sql[index]
        if char == "-" and sql.startswith("--", index):
            end = sql.find("\n", index)
            index = length if end < 0 else end
            current.append(" ")
            continue
        if char == "/" and sql.startswith("/*", index):
            end = sql.find("*/", index + 2)
            index = length if end < 0 else end + 2
            current.append(" ")
            continue
        if char in ("'", '"'):
            end = index + 1
            while end < length:
                if sql[end] == char:
                    if sql.startswith(char * 2, end):
                        end += 2
                        continue
                    break
                end += 1
            current.append(sql[index : end + 1])
            index = end + 1
            continue
        if char == ";":
            statements.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        index += 1
    statements.append("".join(current).strip())
    return [statement for statement in statements if statement]


def _check_autocommit(config: Mapping[str, object]) -> list[PgBouncerCompatFinding]:
    location = "config.autocommit"
    if "autocommit" not in config:
        return [PgBouncerCompatFinding(location, "autocommit_disabled", ERROR, "autocommit is not set; set autocommit=True")]
    value = config["autocommit"]
    if not isinstance(value, bool):
        message = f"autocommit must be a bool, got {type(value).__name__}"
        return [PgBouncerCompatFinding(location, "autocommit_invalid", ERROR, message)]
    if not value:
        return [PgBouncerCompatFinding(location, "autocommit_disabled", ERROR, "autocommit is False; set autocommit=True")]
    return []


def _check_prepare_threshold(config: Mapping[str, object]) -> list[PgBouncerCompatFinding]:
    location = "config.prepare_threshold"
    if "prepare_threshold" not in config:
        message = "prepare_threshold is not set and defaults to preparing statements; set prepare_threshold=None"
        return [PgBouncerCompatFinding(location, "prepare_threshold_enabled", ERROR, message)]
    value = config["prepare_threshold"]
    if value is None:
        return []
    if isinstance(value, bool) or not isinstance(value, int):
        message = f"prepare_threshold must be None or an int, got {type(value).__name__}"
        return [PgBouncerCompatFinding(location, "prepare_threshold_invalid", ERROR, message)]
    message = f"prepare_threshold is {value}; set prepare_threshold=None"
    return [PgBouncerCompatFinding(location, "prepare_threshold_enabled", ERROR, message)]


def _session_rule(statement: str) -> str | None:
    words = statement.lower().split()
    if not words:
        return None
    if words[0] == "listen":
        return "session_listen"
    if words[0] != "set":
        return None
    second = words[1] if len(words) > 1 else ""
    if second in _SAFE_SET_KEYWORDS:
        return None
    if second == "session" and len(words) > 2 and words[2] == "characteristics":
        return None
    return "session_set"


def _check_statements(statements: list[str]) -> list[PgBouncerCompatFinding]:
    findings = []
    for index, sql in enumerate(statements):
        for statement in split_statements(sql):
            rule = _session_rule(statement)
            if rule is None:
                continue
            kind = "LISTEN" if rule == "session_listen" else "SET"
            summary = " ".join(statement.split())
            message = f"session-level {kind} is not safe under transaction pooling: {summary}"
            findings.append(PgBouncerCompatFinding(f"statements[{index}]", rule, ERROR, message))
    return findings


def lint_pgbouncer_compat(
    config: Mapping[str, object], statements: Iterable[str] = ()
) -> list[PgBouncerCompatFinding]:
    """Lint ``config`` and ``statements`` for PgBouncer transaction pooling.

    ``config`` maps connection setting names to values; keys other than
    ``autocommit`` and ``prepare_threshold`` are ignored. ``statements`` is an
    iterable of SQL strings. Config findings come first, then statement
    findings in input order.

    Raises:
        TypeError: When ``config`` is not a mapping with str keys, or
            ``statements`` is a bare string or holds non-string items.
    """
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping of setting name to value")
    if any(not isinstance(key, str) for key in config):
        raise TypeError("config keys must be str")
    if isinstance(statements, (str, bytes)) or not isinstance(statements, Iterable):
        raise TypeError("statements must be an iterable of str, not a single string")
    statement_list = list(statements)
    if any(not isinstance(sql, str) for sql in statement_list):
        raise TypeError("statements must contain only str items")
    findings = _check_autocommit(config) + _check_prepare_threshold(config)
    findings.extend(_check_statements(statement_list))
    return findings
