"""Audit PostgreSQL view DDL and grants for strict tenant schema isolation.

:func:`audit_view_privileges` reads DDL text together with a map of tenant
roles to the schema each tenant owns, and reports with these rules:

- ``cross_tenant_reference`` (error): a view in one tenant schema reads a
  relation in another tenant's schema;
- ``cross_tenant_grant`` (error): a privilege on a tenant schema or one of its
  objects, or membership in a tenant role, is granted to a role of another
  tenant (``ALTER DEFAULT PRIVILEGES ... IN SCHEMA`` included);
- ``public_grant`` (error): the same is granted to ``PUBLIC``;
- ``write_grant_on_view`` (error): ``INSERT``, ``UPDATE``, ``DELETE``,
  ``TRUNCATE`` or ``ALL`` is granted on a view declared in the text, either by
  name or through ``ALL TABLES IN SCHEMA``, so the view is no longer read-only;
- ``grant_option`` (warning): a tenant privilege or tenant role is granted
  ``WITH GRANT OPTION`` / ``WITH ADMIN OPTION`` and can be re-shared;
- ``missing_security_invoker`` (warning): a non-materialized view in a tenant
  schema lacks ``security_invoker``, so it reads with its owner's privileges
  instead of the caller's;
- ``unqualified_reference`` (warning): a view, a relation a view reads, or a
  granted object has no schema qualifier, so it resolves through
  ``search_path`` and its tenant cannot be verified.

Statements are split as in :mod:`repo_ready.sql_migration_auditor` (comments
removed, string literals blanked). View queries are scanned for ``FROM`` and
``JOIN`` items rather than fully parsed; ``REVOKE`` statements are not netted
against earlier grants. Only the Python standard library is used and findings
are sorted by severity, line, rule and message, so results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass

from .sql_migration_auditor import _IDENT, _IDENT_PART, _split_statements, _split_top_level

__all__ = ["RULES", "SEVERITIES", "ViewPrivilegeFinding", "audit_view_privileges"]

ERROR = "error"
WARNING = "warning"

# Severities from most to least severe; findings are reported in this order.
SEVERITIES = (ERROR, WARNING)

# Rule identifiers in the order findings of equal severity on one line are reported.
RULES = (
    "cross_tenant_reference",
    "cross_tenant_grant",
    "public_grant",
    "write_grant_on_view",
    "grant_option",
    "missing_security_invoker",
    "unqualified_reference",
)

_SEVERITY_ORDER = {severity: index for index, severity in enumerate(SEVERITIES)}
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_FLAGS = re.IGNORECASE | re.DOTALL
_WRITE_PRIVILEGES = frozenset({"INSERT", "UPDATE", "DELETE", "TRUNCATE", "ALL"})
# Functions whose argument syntax uses FROM without naming a relation.
_FROM_FUNCTIONS = frozenset({"extract", "substring", "trim", "overlay"})
_CLAUSE_KEYWORDS = (
    r"(?:WHERE|GROUP|HAVING|ORDER|LIMIT|OFFSET|FETCH|WINDOW|UNION|INTERSECT|EXCEPT|ON|USING"
    r"|JOIN|LEFT|RIGHT|INNER|FULL|CROSS|NATURAL|FOR|WITH)"
)

_VIEW = re.compile(
    rf"CREATE\s+(?:OR\s+REPLACE\s+)?(?:(?:TEMP|TEMPORARY)\s+)?(?:RECURSIVE\s+)?(MATERIALIZED\s+)?VIEW\s+"
    rf"(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s*(?:\([^)]*\)\s*)?(?:USING\s+\w+\s+)?"
    rf"(?:WITH\s*\(([^)]*)\)\s*)?(?:TABLESPACE\s+\S+\s+)?AS\s+(.*)",
    _FLAGS,
)
_SECURITY_INVOKER = re.compile(r"\bsecurity_invoker\b(?:\s*=\s*(\w+))?", _FLAGS)
_CTE = re.compile(
    rf"(?:\bWITH(?:\s+RECURSIVE)?|,)\s*({_IDENT})\s*(?:\([^)]*\)\s*)?AS\s+(?:NOT\s+)?(?:MATERIALIZED\s+)?\(",
    _FLAGS,
)
_FROM_OR_JOIN = re.compile(r"(?<!DISTINCT )\b(FROM|JOIN)\s+", _FLAGS)
_FROM_ITEM = re.compile(
    rf"(?:ONLY\s+|LATERAL\s+)?({_IDENT})(\s*\()?(?:\s+(?:AS\s+)?(?!{_CLAUSE_KEYWORDS}\b)[\w$]+)?\s*(,\s*)?",
    _FLAGS,
)
_OBJECT_GRANT = re.compile(
    r"GRANT\s+(.+?)\s+ON\s+(.+?)\s+TO\s+(.+?)(\s+WITH\s+GRANT\s+OPTION)?(?:\s+GRANTED\s+BY\s+.+)?", _FLAGS
)
_ROLE_GRANT = re.compile(r"GRANT\s+(.+?)\s+TO\s+(.+?)((?:\s+WITH\s+\w+\s+\w+)*)(?:\s+GRANTED\s+BY\s+.+)?", _FLAGS)
_ADMIN_OPTION = re.compile(r"\bWITH\s+ADMIN\s+(?:OPTION|TRUE)\b", _FLAGS)
_DEFAULT_PRIVILEGES = re.compile(
    r"ALTER\s+DEFAULT\s+PRIVILEGES\s+(?:FOR\s+(?:ROLE|USER)\s+.+?\s+)?IN\s+SCHEMA\s+(.+?)\s+"
    r"GRANT\s+(.+?)\s+ON\s+\w+\s+TO\s+(.+?)(\s+WITH\s+GRANT\s+OPTION)?",
    _FLAGS,
)
_ALL_IN_SCHEMA = re.compile(
    r"ALL\s+(TABLES|SEQUENCES|FUNCTIONS|PROCEDURES|ROUTINES)\s+IN\s+SCHEMA\s+(.+)", _FLAGS
)
_ON_SCHEMA = re.compile(r"SCHEMA\s+(.+)", _FLAGS)
_UNSCOPED_OBJECT = re.compile(
    r"(?:DATABASE|LANGUAGE|TABLESPACE|FOREIGN\s+DATA\s+WRAPPER|FOREIGN\s+SERVER|LARGE\s+OBJECT|PARAMETER)\b",
    _FLAGS,
)
_OBJECT_KIND = re.compile(
    r"(?:TABLE|SEQUENCE|FUNCTION|PROCEDURE|ROUTINE|DOMAIN|TYPE|FOREIGN\s+TABLE)\s+", _FLAGS
)
_LEADING_IDENT = re.compile(_IDENT, _FLAGS)


@dataclass(frozen=True)
class ViewPrivilegeFinding:
    """One isolation problem: ``line`` is the 1-based line the statement starts on."""

    line: int
    rule: str
    severity: str
    subject: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class _Grant:
    """A parsed object grant: ``targets`` are ``(schema, display name)`` pairs."""

    line: int
    privileges: frozenset[str]
    targets: tuple[tuple[str | None, str], ...]
    views: tuple[str, ...]
    grantees: tuple[str, ...]
    with_option: bool


def _parts(raw: str) -> tuple[str, ...]:
    """Split a possibly qualified identifier into normalised parts."""
    return tuple(quoted.replace('""', '"') if quoted else bare.lower() for quoted, bare in _IDENT_PART.findall(raw))


def _schema_of(parts: tuple[str, ...]) -> str | None:
    return parts[-2] if len(parts) >= 2 else None


def _privilege_names(text: str) -> frozenset[str]:
    return frozenset(item.split()[0].split("(")[0].upper() for item in _split_top_level(text))


def _grantees(text: str) -> tuple[str, ...]:
    names = []
    for item in _split_top_level(text):
        item = re.sub(r"^GROUP\s+", "", item, flags=re.IGNORECASE)
        names.append(".".join(_parts(item)))
    return tuple(names)


def _in_from_function(text: str, index: int) -> bool:
    """Return whether ``index`` sits directly inside a call such as ``EXTRACT(... FROM ...)``."""
    depth = 0
    for i in range(index - 1, -1, -1):
        if text[i] == ")":
            depth += 1
        elif text[i] == "(":
            if depth == 0:
                word = re.search(r"([\w$]+)\s*$", text[:i])
                return bool(word) and word.group(1).lower() in _FROM_FUNCTIONS
            depth -= 1
    return False


def _relations(query: str) -> list[tuple[str, ...]]:
    """Return the relations named after ``FROM`` and ``JOIN`` in ``query``, in first-seen order."""
    found: list[tuple[str, ...]] = []
    for keyword in _FROM_OR_JOIN.finditer(query):
        if _in_from_function(query, keyword.start()):
            continue
        position = keyword.end()
        while item := _FROM_ITEM.match(query, position):
            relation = _parts(item.group(1))
            if not item.group(2) and relation not in found:
                found.append(relation)
            if not item.group(3) or keyword.group(1).upper() == "JOIN":
                break
            position = item.end()
    return found


class _Audit:
    """Findings collected while auditing one DDL text against a tenant map."""

    def __init__(self, tenant_roles: dict[str, str]) -> None:
        self.tenant_roles = tenant_roles
        self.tenant_schemas = frozenset(tenant_roles.values())
        self.findings: list[ViewPrivilegeFinding] = []

    def report(self, line: int, rule: str, severity: str, subject: str, message: str) -> None:
        self.findings.append(ViewPrivilegeFinding(line, rule, severity, subject, message))

    def check_grantee(self, line: int, schema: str, subject: str, what: str, grantee: str) -> None:
        """Report ``what`` (owned by tenant ``schema``) reaching PUBLIC or another tenant's role."""
        if grantee == "public":
            self.report(line, "public_grant", ERROR, subject, f"{what} is granted to PUBLIC")
        elif self.tenant_roles.get(grantee, schema) != schema:
            self.report(
                line,
                "cross_tenant_grant",
                ERROR,
                subject,
                f"{what} is granted to role {grantee} of tenant schema {self.tenant_roles[grantee]}",
            )

    def view(self, line: int, match: re.Match) -> None:
        name = _parts(match.group(2))
        subject = ".".join(name)
        schema = _schema_of(name)
        if schema is None:
            self.report(line, "unqualified_reference", WARNING, subject, f"view {subject} is not schema-qualified")
        is_tenant_view = schema in self.tenant_schemas
        if is_tenant_view and not match.group(1) and not _security_invoker(match.group(3) or ""):
            self.report(
                line,
                "missing_security_invoker",
                WARNING,
                subject,
                f"view {subject} runs with its owner's privileges; set security_invoker = true",
            )
        query = match.group(4)
        ctes = {_parts(cte.group(1)) for cte in _CTE.finditer(query)}
        for relation in _relations(query):
            source = _schema_of(relation)
            reference = ".".join(relation)
            if source is None:
                if relation not in ctes:
                    self.report(
                        line,
                        "unqualified_reference",
                        WARNING,
                        subject,
                        f"view {subject} reads unqualified relation {reference}",
                    )
            elif is_tenant_view and source in self.tenant_schemas and source != schema:
                self.report(
                    line,
                    "cross_tenant_reference",
                    ERROR,
                    subject,
                    f"view {subject} in tenant schema {schema} reads {reference} from tenant schema {source}",
                )

    def grant(self, grant: _Grant) -> None:
        privileges = ", ".join(sorted(grant.privileges))
        for schema, subject in grant.targets:
            if schema is None:
                message = f"granted object {subject} is not schema-qualified"
                self.report(grant.line, "unqualified_reference", WARNING, subject, message)
                continue
            if schema not in self.tenant_schemas:
                continue
            for grantee in grant.grantees:
                self.check_grantee(grant.line, schema, subject, f"{privileges} on {subject}", grantee)
            if grant.with_option:
                self.report(
                    grant.line,
                    "grant_option",
                    WARNING,
                    subject,
                    f"{privileges} on {subject} is granted WITH GRANT OPTION and can be re-shared",
                )
        written = sorted(grant.privileges & _WRITE_PRIVILEGES)
        for view in grant.views:
            self.report(
                grant.line,
                "write_grant_on_view",
                ERROR,
                view,
                f"{', '.join(written)} on read-only view {view} is granted",
            )

    def role_grant(self, line: int, match: re.Match) -> None:
        grantees = _grantees(match.group(2))
        admin = bool(_ADMIN_OPTION.search(match.group(3)))
        for role in _grantees(match.group(1)):
            schema = self.tenant_roles.get(role)
            if schema is None:
                continue
            for grantee in grantees:
                self.check_grantee(line, schema, role, f"membership in tenant role {role}", grantee)
            if admin:
                self.report(
                    line,
                    "grant_option",
                    WARNING,
                    role,
                    f"membership in tenant role {role} is granted WITH ADMIN OPTION and can be re-shared",
                )


def _security_invoker(options: str) -> bool:
    match = _SECURITY_INVOKER.search(options)
    return bool(match) and (match.group(1) is None or match.group(1).lower() in ("true", "on", "yes", "1"))


def _object_grant(line: int, match: re.Match, views: set[tuple[str, ...]]) -> _Grant | None:
    """Parse ``GRANT ... ON ... TO ...``; return ``None`` for objects outside any schema."""
    privileges = _privilege_names(match.group(1))
    objects = match.group(2)
    write = bool(privileges & _WRITE_PRIVILEGES)
    targets: list[tuple[str | None, str]] = []
    covered: list[str] = []
    if all_in := _ALL_IN_SCHEMA.fullmatch(objects):
        kind = all_in.group(1).lower()
        for raw in _split_top_level(all_in.group(2)):
            schema = ".".join(_parts(raw))
            targets.append((schema, f"all {kind} in schema {schema}"))
            if write and kind == "tables":
                covered.extend(".".join(view) for view in views if _schema_of(view) == schema)
    elif on_schema := _ON_SCHEMA.fullmatch(objects):
        for raw in _split_top_level(on_schema.group(1)):
            schema = ".".join(_parts(raw))
            targets.append((schema, f"schema {schema}"))
    elif _UNSCOPED_OBJECT.match(objects):
        return None
    else:
        if kind_prefix := _OBJECT_KIND.match(objects):
            objects = objects[kind_prefix.end() :]
        for raw in _split_top_level(objects):
            ident = _LEADING_IDENT.match(raw)
            name = _parts(ident.group()) if ident else (raw,)
            targets.append((_schema_of(name), ".".join(name)))
            if write and name in views:
                covered.append(".".join(name))
    return _Grant(
        line,
        privileges,
        tuple(targets),
        tuple(dict.fromkeys(covered)),
        _grantees(match.group(3)),
        bool(match.group(4)),
    )


def _default_grant(line: int, match: re.Match) -> _Grant:
    """Parse ``ALTER DEFAULT PRIVILEGES ... IN SCHEMA ... GRANT ...``."""
    schemas = [".".join(_parts(raw)) for raw in _split_top_level(match.group(1))]
    return _Grant(
        line,
        _privilege_names(match.group(2)),
        tuple((schema, f"default privileges in schema {schema}") for schema in schemas),
        (),
        _grantees(match.group(3)),
        bool(match.group(4)),
    )


def _validated_tenant_roles(tenant_roles: object) -> dict[str, str]:
    if not isinstance(tenant_roles, Mapping):
        raise TypeError("tenant_roles must be a mapping of role name to tenant schema")
    if not tenant_roles:
        raise ValueError("tenant_roles must map at least one role to a tenant schema")
    validated: dict[str, str] = {}
    for role, schema in tenant_roles.items():
        if not isinstance(role, str) or not isinstance(schema, str):
            raise TypeError("tenant_roles keys and values must be strings")
        if not role.strip() or not schema.strip():
            raise ValueError("tenant_roles keys and values must be non-empty")
        if role.strip().lower() == "public":
            raise ValueError("PUBLIC cannot be a tenant role")
        validated[role.strip()] = schema.strip()
    return validated


def audit_view_privileges(sql_text: str, tenant_roles: Mapping[str, str]) -> list[ViewPrivilegeFinding]:
    """Audit ``sql_text`` against ``tenant_roles``, a map of role name to the tenant schema it owns.

    Names are compared as PostgreSQL stores them: unquoted identifiers in the
    text are lower-cased, so pass catalog names. Several roles may share one
    tenant schema; roles not in the map (such as administrators) are trusted.
    Findings are ordered by ``SEVERITIES``, line, ``RULES`` order and message.

    Raises ``TypeError`` when ``sql_text`` is not a string or ``tenant_roles``
    is not a string-to-string mapping, and ``ValueError`` when ``tenant_roles``
    is empty, holds blank names or names ``PUBLIC`` as a tenant role.
    """
    if not isinstance(sql_text, str):
        raise TypeError("sql_text must be a string")
    roles = _validated_tenant_roles(tenant_roles)
    statements = _split_statements(sql_text)
    views = {_parts(match.group(2)) for _, statement in statements if (match := _VIEW.fullmatch(statement))}
    audit = _Audit(roles)
    for line, statement in statements:
        if match := _VIEW.fullmatch(statement):
            audit.view(line, match)
        elif match := _DEFAULT_PRIVILEGES.fullmatch(statement):
            audit.grant(_default_grant(line, match))
        elif match := _OBJECT_GRANT.fullmatch(statement):
            if grant := _object_grant(line, match, views):
                audit.grant(grant)
        elif match := _ROLE_GRANT.fullmatch(statement):
            audit.role_grant(line, match)
    return sorted(
        audit.findings,
        key=lambda f: (_SEVERITY_ORDER[f.severity], f.line, _RULE_ORDER[f.rule], f.message),
    )
