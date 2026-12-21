"""Lint PostgreSQL GRANT/REVOKE scripts for least-privilege read-only roles.

:func:`lint_role_grants` replays the ``GRANT``, ``REVOKE`` and
``ALTER DEFAULT PRIVILEGES`` statements of a SQL script in order and reports
what the read-only roles (analytical readers, partner accounts and so on)
still hold at the end of the script:

- ``write_privilege`` (error): a write privilege on a table, sequence,
  schema, database, tablespace, large object or parameter, such as
  ``INSERT``, ``UPDATE``, ``DELETE``, ``TRUNCATE``, ``CREATE`` or ``ALL``;
  default privileges for future objects count as well;
- ``forbidden_table`` (error): any privilege, even ``SELECT``, on a forbidden
  base table, granted directly or through ``ON ALL TABLES IN SCHEMA``;
- ``grant_option`` (warning): a privilege granted ``WITH GRANT OPTION``, which
  lets the read-only role hand it on to other roles;
- ``role_membership`` (warning): membership in a role that is not itself
  read-only, through which privileges can be inherited;
- ``unparsed_statement`` (warning): a GRANT/REVOKE statement this linter
  could not understand and therefore could not check.

Grants to ``PUBLIC`` apply to every role, so they are checked as if made to a
read-only role. A ``REVOKE`` cancels earlier matching grants; revoking from
``ALL TABLES IN SCHEMA s`` also cancels grants on individual tables of
``s``. Revoking a single privilege does not narrow an earlier ``ALL`` grant,
which keeps the result on the safe side.

Role, schema and table names are compared as PostgreSQL stores them:
unquoted SQL identifiers fold to lower case, double-quoted ones are kept
verbatim, and unqualified table or sequence names resolve to
``default_schema``. Only the Python standard library is used and findings
are sorted by line, rule, role and object, so results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass

__all__ = ["RULES", "RoleGrantFinding", "lint_role_grants"]

ERROR = "error"
WARNING = "warning"

# Rule identifiers in the order findings on the same line are reported.
RULES = ("write_privilege", "forbidden_table", "grant_option", "role_membership", "unparsed_statement")

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

PUBLIC = "PUBLIC"

_KNOWN_PRIVILEGES = frozenset(
    {
        "ALL",
        "ALTER SYSTEM",
        "CONNECT",
        "CREATE",
        "DELETE",
        "EXECUTE",
        "INSERT",
        "MAINTAIN",
        "REFERENCES",
        "SELECT",
        "SET",
        "TEMPORARY",
        "TRIGGER",
        "TRUNCATE",
        "UPDATE",
        "USAGE",
    }
)

# Privileges that let a role change data or create objects, per object class.
_WRITE_PRIVILEGES = {
    "TABLE": frozenset({"INSERT", "UPDATE", "DELETE", "TRUNCATE", "REFERENCES", "TRIGGER", "MAINTAIN"}),
    "SEQUENCE": frozenset({"UPDATE"}),
    "SCHEMA": frozenset({"CREATE"}),
    "DATABASE": frozenset({"CREATE"}),
    "TABLESPACE": frozenset({"CREATE"}),
    "LARGE OBJECT": frozenset({"UPDATE"}),
    "PARAMETER": frozenset({"SET", "ALTER SYSTEM"}),
}

# ``GRANT ... ON <kind> name`` object kinds whose names are listed verbatim.
_NAMED_KINDS = {
    ("TABLE",): "TABLE",
    ("SEQUENCE",): "SEQUENCE",
    ("SCHEMA",): "SCHEMA",
    ("DATABASE",): "DATABASE",
    ("TABLESPACE",): "TABLESPACE",
    ("PARAMETER",): "PARAMETER",
}
_OPAQUE_KINDS = {
    ("LARGE", "OBJECT"): "LARGE OBJECT",
    ("FOREIGN", "DATA", "WRAPPER"): "FOREIGN DATA WRAPPER",
    ("FOREIGN", "SERVER"): "FOREIGN SERVER",
    ("FUNCTION",): "FUNCTION",
    ("PROCEDURE",): "FUNCTION",
    ("ROUTINE",): "FUNCTION",
    ("LANGUAGE",): "LANGUAGE",
    ("TYPE",): "TYPE",
    ("DOMAIN",): "TYPE",
}
_SCHEMA_WIDE_KINDS = {
    "TABLES": "TABLE",
    "SEQUENCES": "SEQUENCE",
    "FUNCTIONS": "FUNCTION",
    "PROCEDURES": "FUNCTION",
    "ROUTINES": "FUNCTION",
}
_DEFAULT_KINDS = {
    "TABLES": "TABLE",
    "SEQUENCES": "SEQUENCE",
    "FUNCTIONS": "FUNCTION",
    "ROUTINES": "FUNCTION",
    "TYPES": "TYPE",
    "SCHEMAS": "SCHEMA",
}

_TOKEN = re.compile(
    r"""
    (?P<space>\s+)
    |(?P<comment>--[^\n]*|/\*.*?\*/)
    |(?P<quoted>"(?:[^"]|"")*")
    |(?P<string>'(?:[^']|'')*')
    |(?P<word>[^\W\d][\w$]*)
    |(?P<number>\d+)
    |(?P<symbol>.)
    """,
    re.VERBOSE | re.DOTALL,
)
_IDENTIFIER = re.compile(r"[^\W\d][\w$]*")

# A grant target: (object class, scope, name). The scope is ``object`` for a
# named object, ``schema`` for ``ALL <kind> IN SCHEMA name`` and ``default``
# for ``ALTER DEFAULT PRIVILEGES [IN SCHEMA name]`` (name ``*`` without one).
_Target = tuple[str, str, str]
_ObjectParser = Callable[[Sequence["_Token"]], "list[_Target] | None"]


@dataclass(frozen=True)
class RoleGrantFinding:
    """One least-privilege violation: ``line`` is the 1-based line of the statement."""

    line: int
    rule: str
    severity: str
    role: str
    object: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    line: int


@dataclass(frozen=True)
class _Change:
    """A parsed GRANT or REVOKE: ``option_only`` revokes just the grant/admin option."""

    grant: bool
    privileges: tuple[str, ...]
    targets: tuple[_Target, ...]
    roles: tuple[str, ...]
    grant_option: bool = False
    option_only: bool = False


def _tokenize(sql: str) -> list[_Token]:
    tokens = []
    line = 1
    for match in _TOKEN.finditer(sql):
        kind, text = match.lastgroup or "symbol", match.group()
        if kind == "symbol" and (text in "\"'" or sql.startswith("/*", match.start())):
            raise ValueError(f"unterminated quoted identifier, string or comment on line {line}")
        if kind not in ("space", "comment"):
            tokens.append(_Token(kind, text, line))
        line += text.count("\n")
    return tokens


def _statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = [[]]
    for token in tokens:
        if token.kind == "symbol" and token.text == ";":
            statements.append([])
        else:
            statements[-1].append(token)
    return [statement for statement in statements if statement]


def _keyword(token: _Token) -> str:
    return token.text.upper() if token.kind == "word" else ""


def _identifier(token: _Token) -> str | None:
    if token.kind == "word":
        return token.text.lower()
    if token.kind == "quoted":
        return token.text[1:-1].replace('""', '"')
    return None


def _find_keyword(tokens: Sequence[_Token], keywords: frozenset[str]) -> int | None:
    """Return the index of the first top-level token among ``keywords``."""
    depth = 0
    for index, token in enumerate(tokens):
        if token.kind == "symbol" and token.text in "()":
            depth += 1 if token.text == "(" else -1
        elif depth == 0 and _keyword(token) in keywords:
            return index
    return None


def _split_commas(tokens: Sequence[_Token]) -> list[list[_Token]]:
    parts: list[list[_Token]] = [[]]
    depth = 0
    for token in tokens:
        if token.kind == "symbol" and token.text in "()":
            depth += 1 if token.text == "(" else -1
        if depth == 0 and token.kind == "symbol" and token.text == ",":
            parts.append([])
        else:
            parts[-1].append(token)
    return parts


def _names(tokens: Sequence[_Token]) -> list[str] | None:
    """Parse a comma-separated list of (possibly qualified) identifiers."""
    names = []
    for part in _split_commas(tokens):
        pieces = []
        for index, token in enumerate(part):
            if index % 2:
                if token.kind != "symbol" or token.text != ".":
                    return None
                continue
            name = _identifier(token)
            if name is None:
                return None
            pieces.append(name)
        if not pieces or len(part) % 2 == 0:
            return None
        names.append(".".join(pieces))
    return names


def _privileges(tokens: Sequence[_Token]) -> tuple[str, ...] | None:
    privileges = []
    for part in _split_commas(tokens):
        depth = 0
        words = []
        for token in part:
            if token.kind == "symbol" and token.text in "()":
                depth += 1 if token.text == "(" else -1
            elif depth == 0:
                words.append(_keyword(token))
        privilege = " ".join(words)
        privilege = {"ALL PRIVILEGES": "ALL", "TEMP": "TEMPORARY"}.get(privilege, privilege)
        if privilege not in _KNOWN_PRIVILEGES:
            return None
        privileges.append(privilege)
    return tuple(privileges)


def _grantees(tokens: Sequence[_Token]) -> tuple[str, ...] | None:
    roles = []
    for part in _split_commas(tokens):
        if len(part) == 2 and _keyword(part[0]) == "GROUP":
            part = part[1:]
        if len(part) != 1:
            return None
        keyword = _keyword(part[0])
        if keyword in (PUBLIC, "CURRENT_USER", "CURRENT_ROLE", "SESSION_USER"):
            roles.append(keyword)
            continue
        role = _identifier(part[0])
        if role is None:
            return None
        roles.append(role)
    return tuple(roles)


def _qualify(name: str, default_schema: str) -> str:
    return name if "." in name else f"{default_schema}.{name}"


def _object_targets(tokens: Sequence[_Token], default_schema: str) -> list[_Target] | None:
    """Parse the object part of ``GRANT ... ON <objects> TO ...``."""
    words = tuple(_keyword(token) for token in tokens)
    if words[:1] == ("ALL",):
        if len(words) < 5 or words[1] not in _SCHEMA_WIDE_KINDS or words[2:4] != ("IN", "SCHEMA"):
            return None
        schemas = _names(tokens[4:])
        if schemas is None or any("." in schema for schema in schemas):
            return None
        return [(_SCHEMA_WIDE_KINDS[words[1]], "schema", schema) for schema in schemas]
    for kinds in (_OPAQUE_KINDS, _NAMED_KINDS):
        for prefix, object_class in kinds.items():
            if words[: len(prefix)] == prefix and len(words) > len(prefix):
                rest = tokens[len(prefix) :]
                if kinds is _OPAQUE_KINDS:
                    return [(object_class, "object", " ".join(token.text for token in rest))]
                names = _names(rest)
                if names is None:
                    return None
                if object_class in ("TABLE", "SEQUENCE"):
                    names = [_qualify(name, default_schema) for name in names]
                return [(object_class, "object", name) for name in names]
    names = _names(tokens)
    if names is None:
        return None
    return [("TABLE", "object", _qualify(name, default_schema)) for name in names]


def _parse_change(
    body: Sequence[_Token],
    grant: bool,
    parse_objects: _ObjectParser,
    allow_membership: bool,
) -> _Change | None:
    """Parse what follows the GRANT or REVOKE keyword."""
    option_only = False
    if not grant:
        words = [_keyword(token) for token in body[:3]]
        if words in (["GRANT", "OPTION", "FOR"], ["ADMIN", "OPTION", "FOR"], ["INHERIT", "OPTION", "FOR"],
                     ["SET", "OPTION", "FOR"]):
            option_only = True
            body = body[3:]
    separator = _find_keyword(body, frozenset({"TO"} if grant else {"FROM"}))
    if separator is None:
        return None
    head, tail = body[:separator], body[separator + 1 :]
    end = _find_keyword(tail, frozenset({"WITH", "GRANTED", "CASCADE", "RESTRICT"}))
    if end is None:
        end = len(tail)
    roles = _grantees(tail[:end])
    if roles is None:
        return None
    grant_option = [_keyword(token) for token in tail[end : end + 3]] == ["WITH", "GRANT", "OPTION"]
    on = _find_keyword(head, frozenset({"ON"}))
    if on is None:
        if not allow_membership:
            return None
        granted = _names(head)
        if granted is None or any("." in name for name in granted):
            return None
        targets = [("ROLE", "object", name) for name in granted]
        return _Change(grant, ("MEMBER",), tuple(targets), roles, False, option_only)
    privileges = _privileges(head[:on])
    targets = parse_objects(head[on + 1 :])
    if privileges is None or not targets:
        return None
    return _Change(grant, privileges, tuple(targets), roles, grant_option, option_only)


def _parse_default_privileges(tokens: Sequence[_Token]) -> _Change | None:
    """Parse ``ALTER DEFAULT PRIVILEGES [FOR ROLE r] [IN SCHEMA s] GRANT|REVOKE ...``."""
    action = _find_keyword(tokens, frozenset({"GRANT", "REVOKE"}))
    if action is None:
        return None
    schemas = ["*"]
    prefix = list(tokens[:action])
    while prefix:
        clause = [_keyword(token) for token in prefix[:2]]
        if clause not in (["FOR", "ROLE"], ["FOR", "USER"], ["IN", "SCHEMA"]):
            return None
        stop = _find_keyword(prefix[2:], frozenset({"FOR", "IN"}))
        stop = len(prefix) if stop is None else stop + 2
        names = _names(prefix[2:stop])
        if names is None:
            return None
        if clause[0] == "IN":
            schemas = names
        prefix = prefix[stop:]

    def parse_objects(objects: Sequence[_Token]) -> list[_Target] | None:
        if len(objects) != 1 or _keyword(objects[0]) not in _DEFAULT_KINDS:
            return None
        return [(_DEFAULT_KINDS[_keyword(objects[0])], "default", schema) for schema in schemas]

    grant = _keyword(tokens[action]) == "GRANT"
    return _parse_change(tokens[action + 1 :], grant, parse_objects, allow_membership=False)


def _covers(revoked: _Target, granted: _Target) -> bool:
    if revoked == granted:
        return True
    revoked_class, revoked_scope, revoked_name = revoked
    granted_class, granted_scope, granted_name = granted
    return (
        revoked_class == granted_class
        and revoked_scope == "schema"
        and granted_scope == "object"
        and granted_name.partition(".")[0] == revoked_name
    )


def _describe(target: _Target) -> str:
    object_class, scope, name = target
    kind = object_class.lower()
    if scope == "schema":
        return f"all {kind}s in schema {name}"
    if scope == "default":
        where = "" if name == "*" else f" in schema {name}"
        return f"default privileges for future {kind}s{where}"
    return f"{kind} {name}"


def _who(role: str) -> str:
    return "PUBLIC (inherited by every read-only role)" if role == PUBLIC else f"read-only role {role}"


def _is_write(object_class: str, privilege: str) -> bool:
    writes = _WRITE_PRIVILEGES.get(object_class, frozenset())
    return privilege in writes or (privilege == "ALL" and bool(writes))


def _forbidden_in(target: _Target, forbidden: frozenset[str]) -> list[str]:
    object_class, scope, name = target
    if object_class != "TABLE":
        return []
    if scope == "object":
        return [name] if name in forbidden else []
    if scope == "schema":
        return sorted(table for table in forbidden if table.partition(".")[0] == name)
    return []


def _role_names(values: Iterable[str], label: str) -> frozenset[str]:
    if isinstance(values, str) or not isinstance(values, Iterable):
        raise TypeError(f"{label} must be an iterable of strings")
    names = set()
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"{label} must contain only strings")
        if not value.strip():
            raise ValueError(f"{label} must not contain empty names")
        names.add(value.strip())
    return frozenset(names)


def _table_names(values: Iterable[str], default_schema: str) -> frozenset[str]:
    tables = set()
    for name in _role_names(values, "forbidden_tables"):
        parts = name.split(".")
        if len(parts) > 2 or not all(_IDENTIFIER.fullmatch(part) for part in parts):
            raise ValueError(f"forbidden table {name!r} must be 'table' or 'schema.table'")
        tables.add(_qualify(name, default_schema))
    return frozenset(tables)


def lint_role_grants(
    sql: str,
    read_only_roles: Iterable[str],
    forbidden_tables: Iterable[str] = (),
    *,
    default_schema: str = "public",
) -> list[RoleGrantFinding]:
    """Lint the privileges ``sql`` leaves with the read-only roles.

    ``read_only_roles`` names the roles that must stay read-only and
    ``forbidden_tables`` the base tables (``table`` or ``schema.table``) they
    must not reach at all. Findings are sorted by line, ``RULES`` order, role
    and object.

    Raises:
        TypeError: When an argument has the wrong type.
        ValueError: When no read-only role is given, a name is empty or
            malformed, or ``sql`` holds an unterminated quote or comment.
    """
    if not isinstance(sql, str):
        raise TypeError("sql must be a string")
    if not isinstance(default_schema, str) or not _IDENTIFIER.fullmatch(default_schema):
        raise ValueError("default_schema must be a plain schema name")
    read_only = _role_names(read_only_roles, "read_only_roles")
    if not read_only:
        raise ValueError("read_only_roles must name at least one role")
    forbidden = _table_names(forbidden_tables, default_schema)

    def parse_objects(objects: Sequence[_Token]) -> list[_Target] | None:
        return _object_targets(objects, default_schema)

    findings: list[RoleGrantFinding] = []
    # (role, target, privilege) -> [line of the grant, held WITH GRANT OPTION]
    held: dict[tuple[str, _Target, str], list] = {}
    for statement in _statements(_tokenize(sql)):
        line = statement[0].line
        words = [_keyword(token) for token in statement[:3]]
        if words[0] in ("GRANT", "REVOKE"):
            change = _parse_change(statement[1:], words[0] == "GRANT", parse_objects, allow_membership=True)
        elif words == ["ALTER", "DEFAULT", "PRIVILEGES"]:
            change = _parse_default_privileges(statement[3:])
        else:
            continue
        if change is None:
            text = " ".join(token.text for token in statement)
            snippet = text if len(text) <= 80 else text[:77] + "..."
            message = f"could not parse privilege statement: {snippet}"
            findings.append(RoleGrantFinding(line, "unparsed_statement", WARNING, "", "", message))
            continue
        if change.grant:
            for role in change.roles:
                if role not in read_only and role != PUBLIC:
                    continue
                for target in change.targets:
                    for privilege in change.privileges:
                        state = held.setdefault((role, target, privilege), [line, False])
                        state[1] = state[1] or change.grant_option
            continue
        for key in list(held):
            role, target, privilege = key
            if (
                role in change.roles
                and (privilege in change.privileges or "ALL" in change.privileges)
                and any(_covers(revoked, target) for revoked in change.targets)
            ):
                if change.option_only:
                    held[key][1] = False
                else:
                    del held[key]

    groups: dict[tuple[str, _Target], list[tuple[int, str, bool]]] = {}
    for (role, target, privilege), (line, grant_option) in held.items():
        groups.setdefault((role, target), []).append((line, privilege, grant_option))
    for (role, target), grants in groups.items():
        description = _describe(target)
        object_class, _, name = target
        first = min(line for line, _, _ in grants)
        privileges = ", ".join(sorted({privilege for _, privilege, _ in grants}))
        if object_class == "ROLE":
            if name not in read_only:
                message = f"{_who(role)} is granted membership in role {name}, which is not read-only"
                findings.append(RoleGrantFinding(first, "role_membership", WARNING, role, description, message))
            continue
        for line, privilege, _ in grants:
            if _is_write(object_class, privilege):
                message = f"{_who(role)} is granted write privilege {privilege} on {description}"
                findings.append(RoleGrantFinding(line, "write_privilege", ERROR, role, description, message))
        for table in _forbidden_in(target, forbidden):
            via = "" if target[1] == "object" else f" via {description}"
            message = f"{_who(role)} is granted {privileges} on forbidden table {table}{via}"
            findings.append(RoleGrantFinding(first, "forbidden_table", ERROR, role, f"table {table}", message))
        delegable = [(line, privilege) for line, privilege, grant_option in grants if grant_option]
        if delegable:
            options = ", ".join(sorted({privilege for _, privilege in delegable}))
            message = f"{_who(role)} can re-grant {options} on {description} (WITH GRANT OPTION)"
            line = min(line for line, _ in delegable)
            findings.append(RoleGrantFinding(line, "grant_option", WARNING, role, description, message))
    return sorted(findings, key=lambda f: (f.line, _RULE_ORDER[f.rule], f.role, f.object, f.message))
