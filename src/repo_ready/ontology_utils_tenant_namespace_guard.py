"""Per-tenant schema and prefix isolation for multi-tenant ontology queries.

Each tenant owns exactly one schema and a set of prefix bindings whose IRI
bases nobody else may claim.  A :class:`NamespaceRegistry` holds every tenant
plus the shared vocabularies (``rdf``, ``owl``, ...) that all tenants may
read.  :func:`check_query` inspects a SPARQL-style :class:`OntologyQuery` and
reports every :class:`Violation` that would let the query read or write
outside its tenant; :func:`enforce_query` raises :class:`IsolationError`
instead.

Isolation rules:

* the query must target the tenant's own schema;
* every ``PREFIX`` declaration must bind to the tenant's IRI for that name,
  or to a shared vocabulary IRI;
* every full ``<iri>`` reference must fall under the tenant's bases or a
  shared base;
* every prefixed name (``ex:Thing``) must use a declared prefix.

The guard behaves identically for public repo and private repo deployments:
it is pure, deterministic and uses only the standard library.  Violations are
sorted, so the same query always yields the same report.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from urllib.parse import urlsplit

_TENANT_ID_RE = re.compile(r"[a-z][a-z0-9_-]{0,62}")
_SCHEMA_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,62}")
_PREFIX_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")

_PREFIX_DECL_RE = re.compile(
    r"^[ \t]*PREFIX[ \t]+([A-Za-z][A-Za-z0-9_-]*)?:[ \t]*<([^<>\s]*)>[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_IRI_REF_RE = re.compile(r"<([^<>\s]+)>")
_STRING_RE = re.compile(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'')
_PREFIXED_NAME_RE = re.compile(
    r"(?<![\w:?$\-])([A-Za-z][A-Za-z0-9_-]*)?:([A-Za-z0-9_][A-Za-z0-9_.-]*)"
)

DEFAULT_SHARED_PREFIXES: Mapping[str, str] = MappingProxyType(
    {
        "owl": "http://www.w3.org/2002/07/owl#",
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
        "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
        "xsd": "http://www.w3.org/2001/XMLSchema#",
    }
)


class TenantNamespaceError(ValueError):
    """Raised for malformed tenants, registries or queries."""


class IsolationError(TenantNamespaceError):
    """Raised by :func:`enforce_query` when a query crosses tenant bounds."""

    def __init__(self, tenant_id: str, violations: tuple[Violation, ...]) -> None:
        self.tenant_id = tenant_id
        self.violations = violations
        lines = [f"{len(violations)} isolation violation(s) for tenant {tenant_id!r}:"]
        lines.extend(f"  {violation.describe()}" for violation in violations)
        super().__init__("\n".join(lines))


@dataclass(frozen=True, order=True)
class Violation:
    """One reason a query is not isolated to its tenant."""

    code: str
    subject: str
    detail: str

    def describe(self) -> str:
        return f"[{self.code}] {self.subject}: {self.detail}"


def _validate_iri_base(iri: str, label: str) -> str:
    if not isinstance(iri, str) or not iri:
        raise TenantNamespaceError(f"{label} must be a non-empty string")
    if any(ch.isspace() or ch in "<>\"{}|\\^`" for ch in iri):
        raise TenantNamespaceError(f"{label} contains illegal IRI characters: {iri!r}")
    parts = urlsplit(iri)
    if not parts.scheme or not (parts.netloc or parts.path):
        raise TenantNamespaceError(f"{label} must be an absolute IRI: {iri!r}")
    if not iri.endswith(("/", "#")):
        raise TenantNamespaceError(f"{label} must end with '/' or '#': {iri!r}")
    return iri


def _validate_prefixes(prefixes: Mapping[str, str], owner: str) -> Mapping[str, str]:
    if not isinstance(prefixes, Mapping):
        raise TenantNamespaceError(f"{owner} prefixes must be a mapping")
    checked: dict[str, str] = {}
    for name in sorted(prefixes):
        if not isinstance(name, str) or not _PREFIX_NAME_RE.fullmatch(name):
            raise TenantNamespaceError(f"{owner} has invalid prefix name: {name!r}")
        checked[name] = _validate_iri_base(prefixes[name], f"{owner} prefix {name!r}")
    return MappingProxyType(checked)


def _bases_overlap(first: str, second: str) -> bool:
    return first.startswith(second) or second.startswith(first)


@dataclass(frozen=True)
class TenantNamespace:
    """A tenant, the schema it owns and the prefix bindings it may use.

    ``prefixes`` maps prefix names to IRI bases; it is validated and frozen at
    construction time.  Invalid values raise :class:`TenantNamespaceError`.
    """

    tenant_id: str
    schema: str
    prefixes: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.tenant_id, str) or not _TENANT_ID_RE.fullmatch(
            self.tenant_id
        ):
            raise TenantNamespaceError(f"invalid tenant_id: {self.tenant_id!r}")
        if not isinstance(self.schema, str) or not _SCHEMA_RE.fullmatch(self.schema):
            raise TenantNamespaceError(
                f"tenant {self.tenant_id!r} has invalid schema: {self.schema!r}"
            )
        prefixes = _validate_prefixes(self.prefixes, f"tenant {self.tenant_id!r}")
        if not prefixes:
            raise TenantNamespaceError(
                f"tenant {self.tenant_id!r} must declare at least one prefix"
            )
        object.__setattr__(self, "prefixes", prefixes)

    @property
    def bases(self) -> tuple[str, ...]:
        """Sorted, de-duplicated IRI bases owned by this tenant."""
        return tuple(sorted(set(self.prefixes.values())))


@dataclass(frozen=True)
class OntologyQuery:
    """A query issued on behalf of ``tenant_id`` against ``schema``."""

    tenant_id: str
    schema: str
    text: str

    def __post_init__(self) -> None:
        for name in ("tenant_id", "schema", "text"):
            if not isinstance(getattr(self, name), str):
                raise TenantNamespaceError(f"query {name} must be a string")
        if not self.text.strip():
            raise TenantNamespaceError("query text must not be empty")


@dataclass(frozen=True)
class QueryTerms:
    """Namespace-relevant terms extracted from query text."""

    prefixes: tuple[tuple[str, str], ...]
    iris: tuple[str, ...]
    prefixed_names: tuple[tuple[str, str], ...]


def extract_query_terms(text: str) -> QueryTerms:
    """Extract ``PREFIX`` declarations, full IRIs and prefixed names.

    String literals are ignored so that ``"a:b"`` is not mistaken for a
    prefixed name.  The default prefix is reported as ``""``.  Results keep
    first-seen order of declarations and are sorted otherwise.
    """
    if not isinstance(text, str):
        raise TenantNamespaceError("query text must be a string")
    prefixes = tuple(
        (match.group(1) or "", match.group(2))
        for match in _PREFIX_DECL_RE.finditer(text)
    )
    body = _PREFIX_DECL_RE.sub(" ", text)
    body = _STRING_RE.sub(" ", body)
    iris = tuple(sorted(set(_IRI_REF_RE.findall(body))))
    body = _IRI_REF_RE.sub(" ", body)
    names = {
        (match.group(1) or "", match.group(2))
        for match in _PREFIXED_NAME_RE.finditer(body)
    }
    return QueryTerms(prefixes=prefixes, iris=iris, prefixed_names=tuple(sorted(names)))


class NamespaceRegistry:
    """All tenants plus the shared vocabularies every tenant may read.

    Registration fails if a tenant reuses another tenant's id or schema, or
    claims an IRI base that overlaps another tenant's base or a shared base.
    """

    def __init__(
        self,
        tenants: Iterable[TenantNamespace] = (),
        shared_prefixes: Mapping[str, str] = DEFAULT_SHARED_PREFIXES,
    ) -> None:
        self._shared = _validate_prefixes(shared_prefixes, "shared vocabulary")
        self._tenants: dict[str, TenantNamespace] = {}
        for tenant in tenants:
            self.register(tenant)

    @property
    def shared_prefixes(self) -> Mapping[str, str]:
        return self._shared

    @property
    def tenant_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._tenants))

    def register(self, tenant: TenantNamespace) -> None:
        if not isinstance(tenant, TenantNamespace):
            raise TenantNamespaceError("only TenantNamespace values can be registered")
        if tenant.tenant_id in self._tenants:
            raise TenantNamespaceError(f"tenant {tenant.tenant_id!r} already registered")
        for base in tenant.bases:
            for shared in sorted(set(self._shared.values())):
                if _bases_overlap(base, shared):
                    raise TenantNamespaceError(
                        f"tenant {tenant.tenant_id!r} base {base!r} overlaps "
                        f"shared vocabulary {shared!r}"
                    )
        for other in self._tenants.values():
            if other.schema.lower() == tenant.schema.lower():
                raise TenantNamespaceError(
                    f"tenant {tenant.tenant_id!r} schema {tenant.schema!r} is "
                    f"already owned by tenant {other.tenant_id!r}"
                )
            for base in tenant.bases:
                for other_base in other.bases:
                    if _bases_overlap(base, other_base):
                        raise TenantNamespaceError(
                            f"tenant {tenant.tenant_id!r} base {base!r} overlaps "
                            f"tenant {other.tenant_id!r} base {other_base!r}"
                        )
        self._tenants[tenant.tenant_id] = tenant

    def get(self, tenant_id: str) -> TenantNamespace:
        try:
            return self._tenants[tenant_id]
        except (KeyError, TypeError):
            raise TenantNamespaceError(f"unknown tenant: {tenant_id!r}") from None

    def owner_of(self, iri: str) -> str | None:
        """Return the id of the tenant whose base contains ``iri``, if any."""
        for tenant_id in sorted(self._tenants):
            if any(iri.startswith(base) for base in self._tenants[tenant_id].bases):
                return tenant_id
        return None


def _iri_violation(
    registry: NamespaceRegistry, tenant: TenantNamespace, iri: str, subject: str
) -> Violation | None:
    allowed = (*tenant.bases, *registry.shared_prefixes.values())
    if any(iri.startswith(base) for base in allowed):
        return None
    owner = registry.owner_of(iri)
    if owner is not None:
        return Violation("cross_tenant_iri", subject, f"{iri} belongs to tenant {owner!r}")
    return Violation("foreign_iri", subject, f"{iri} is outside the tenant namespace")


def check_query(registry: NamespaceRegistry, query: OntologyQuery) -> tuple[Violation, ...]:
    """Return every isolation violation in ``query``, sorted; empty if clean.

    Raises :class:`TenantNamespaceError` if the query names an unknown tenant.
    """
    if not isinstance(registry, NamespaceRegistry):
        raise TenantNamespaceError("registry must be a NamespaceRegistry")
    if not isinstance(query, OntologyQuery):
        raise TenantNamespaceError("query must be an OntologyQuery")
    tenant = registry.get(query.tenant_id)
    violations: set[Violation] = set()

    if query.schema != tenant.schema:
        violations.add(
            Violation(
                "schema_mismatch",
                query.schema or "<empty>",
                f"tenant {tenant.tenant_id!r} may only query schema {tenant.schema!r}",
            )
        )

    terms = extract_query_terms(query.text)
    declared: dict[str, str] = {}
    for name, iri in terms.prefixes:
        subject = f"PREFIX {name}:"
        if name in declared and declared[name] != iri:
            violations.add(
                Violation("duplicate_prefix", subject, f"redeclared as {iri}")
            )
        declared.setdefault(name, iri)
        expected = tenant.prefixes.get(name, registry.shared_prefixes.get(name))
        if expected is not None and iri != expected:
            violations.add(
                Violation("prefix_rebinding", subject, f"must bind {expected}, not {iri}")
            )
            continue
        problem = _iri_violation(registry, tenant, iri, subject)
        if problem is not None:
            violations.add(problem)

    for iri in terms.iris:
        problem = _iri_violation(registry, tenant, iri, f"<{iri}>")
        if problem is not None:
            violations.add(problem)

    for name, local in terms.prefixed_names:
        if name not in declared:
            violations.add(
                Violation(
                    "undeclared_prefix", f"{name}:{local}", f"prefix {name!r} is not declared"
                )
            )

    return tuple(sorted(violations))


def enforce_query(registry: NamespaceRegistry, query: OntologyQuery) -> None:
    """Raise :class:`IsolationError` unless ``query`` is fully isolated."""
    violations = check_query(registry, query)
    if violations:
        raise IsolationError(query.tenant_id, violations)
