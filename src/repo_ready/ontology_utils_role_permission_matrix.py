"""Least-privilege review of read/write role grants over tenant-partitioned data.

A schema is described by :class:`Relation` entries (tables and views).  Each
relation is either tenant-partitioned, so access is scoped per tenant id, or
shared, so the only valid scope is :data:`ALL_TENANTS` (``"*"``).

:func:`evaluate` compares the :class:`Grant` entries a role actually holds with
the :class:`Requirement` entries it needs and reports :class:`Finding` values:

* ``missing`` (error): a requirement that no grant covers.
* ``write_on_view`` (error): a write grant on a view; views are read-only.
* ``overbroad_tenant`` (warning): an all-tenant grant on a partitioned
  relation that is only needed for specific tenants.
* ``redundant`` (warning): a single-tenant grant already covered by an
  all-tenant grant for the same role, relation and privilege.
* ``unused`` (warning): a grant that covers no requirement.

A grant covers a requirement when role, relation and privilege match and the
grant's tenant is either the requirement's tenant or ``"*"``.  Read and write
are independent privileges: a write grant never satisfies a read requirement.
Results are deterministic: duplicates are collapsed and every output is sorted.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

ALL_TENANTS = "*"
PRIVILEGES: tuple[str, ...] = ("read", "write")
RELATION_KINDS: tuple[str, ...] = ("table", "view")
SIGNATURE = "The Ormas team"

_SEVERITY_RANK = {"error": 0, "warning": 1}


class PermissionMatrixError(ValueError):
    """Raised for malformed relations, grants or requirements."""


def _check_name(value: object, field: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise PermissionMatrixError(
            f"{field} must be a non-empty string without surrounding whitespace, "
            f"got {value!r}"
        )


def _check_privilege(value: object) -> None:
    if value not in PRIVILEGES:
        raise PermissionMatrixError(
            f"privilege must be one of {', '.join(PRIVILEGES)}, got {value!r}"
        )


@dataclass(frozen=True, order=True)
class Relation:
    """A table or view; ``tenant_partitioned`` relations are scoped per tenant."""

    name: str
    kind: str = "table"
    tenant_partitioned: bool = True

    def __post_init__(self) -> None:
        _check_name(self.name, "relation name")
        if self.kind not in RELATION_KINDS:
            raise PermissionMatrixError(
                f"relation {self.name!r}: kind must be one of "
                f"{', '.join(RELATION_KINDS)}, got {self.kind!r}"
            )
        if not isinstance(self.tenant_partitioned, bool):
            raise PermissionMatrixError(
                f"relation {self.name!r}: tenant_partitioned must be a bool"
            )


@dataclass(frozen=True, order=True)
class Access:
    """A role's privilege on a relation for one tenant or ``"*"`` (all tenants)."""

    role: str
    relation: str
    privilege: str
    tenant: str = ALL_TENANTS

    def __post_init__(self) -> None:
        _check_name(self.role, "role")
        _check_name(self.relation, "relation")
        _check_privilege(self.privilege)
        _check_name(self.tenant, "tenant")

    def describe(self) -> str:
        scope = "all tenants" if self.tenant == ALL_TENANTS else f"tenant {self.tenant}"
        return f"{self.role} {self.privilege} {self.relation} ({scope})"


class Grant(Access):
    """Access a role currently holds."""


class Requirement(Access):
    """Access a role needs to do its job."""


@dataclass(frozen=True)
class Finding:
    """One least-privilege problem tied to a grant or requirement."""

    severity: str
    kind: str
    access: Access
    message: str

    def sort_key(self) -> tuple[int, str, str, str, str, str]:
        access = self.access
        return (
            _SEVERITY_RANK[self.severity],
            self.kind,
            access.role,
            access.relation,
            access.privilege,
            access.tenant,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "severity": self.severity,
            "kind": self.kind,
            "role": self.access.role,
            "relation": self.access.relation,
            "privilege": self.access.privilege,
            "tenant": self.access.tenant,
            "message": self.message,
        }


@dataclass(frozen=True, order=True)
class MatrixCell:
    """The tenants a role is granted for one privilege on one relation."""

    role: str
    relation: str
    privilege: str
    tenants: tuple[str, ...]


@dataclass(frozen=True)
class PermissionReport:
    """The granted matrix plus every least-privilege finding, sorted."""

    matrix: tuple[MatrixCell, ...]
    findings: tuple[Finding, ...]

    @property
    def errors(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.severity == "error")

    @property
    def warnings(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.severity == "warning")

    @property
    def is_least_privilege(self) -> bool:
        """True when every requirement is met and no grant exceeds them."""
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        return {
            "least_privilege": self.is_least_privilege,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "matrix": [
                {
                    "role": cell.role,
                    "relation": cell.relation,
                    "privilege": cell.privilege,
                    "tenants": list(cell.tenants),
                }
                for cell in self.matrix
            ],
            "findings": [finding.to_dict() for finding in self.findings],
        }

    def render_markdown(self) -> str:
        verdict = "pass" if self.is_least_privilege else "fail"
        lines = [
            "# Role permission matrix",
            "",
            f"Least-privilege verdict: **{verdict}** "
            f"({len(self.errors)} error(s), {len(self.warnings)} warning(s))",
            "",
            "| Role | Relation | Privilege | Tenants |",
            "| --- | --- | --- | --- |",
        ]
        lines.extend(
            f"| {c.role} | {c.relation} | {c.privilege} | {', '.join(c.tenants)} |"
            for c in self.matrix
        )
        if self.findings:
            lines.extend(["", "## Findings", ""])
            lines.extend(
                f"- **{f.severity}** `{f.kind}`: {f.message}" for f in self.findings
            )
        lines.extend(["", f"-- {SIGNATURE}", ""])
        return "\n".join(lines)


def _index_relations(relations: Iterable[Relation]) -> dict[str, Relation]:
    index: dict[str, Relation] = {}
    for relation in relations:
        if not isinstance(relation, Relation):
            raise PermissionMatrixError(f"expected Relation, got {type(relation).__name__}")
        if relation.name in index:
            raise PermissionMatrixError(f"duplicate relation {relation.name!r}")
        index[relation.name] = relation
    return index


def _validated(
    entries: Iterable[Access], expected: type[Access], relations: dict[str, Relation]
) -> frozenset[Access]:
    label = expected.__name__.lower()
    result: set[Access] = set()
    for entry in entries:
        if not isinstance(entry, expected):
            raise PermissionMatrixError(
                f"expected {expected.__name__}, got {type(entry).__name__}"
            )
        relation = relations.get(entry.relation)
        if relation is None:
            raise PermissionMatrixError(
                f"{label} {entry.describe()} references unknown relation"
            )
        if not relation.tenant_partitioned and entry.tenant != ALL_TENANTS:
            raise PermissionMatrixError(
                f"{label} {entry.describe()} scopes shared relation to a tenant; "
                f"use {ALL_TENANTS!r}"
            )
        if (
            isinstance(entry, Requirement)
            and relation.kind == "view"
            and entry.privilege == "write"
        ):
            raise PermissionMatrixError(
                f"requirement {entry.describe()} needs write on a read-only view"
            )
        result.add(entry)
    return frozenset(result)


def _covers(grant: Access, requirement: Access) -> bool:
    return (
        grant.role == requirement.role
        and grant.relation == requirement.relation
        and grant.privilege == requirement.privilege
        and grant.tenant in (ALL_TENANTS, requirement.tenant)
    )


def _build_matrix(grants: frozenset[Access]) -> tuple[MatrixCell, ...]:
    cells: dict[tuple[str, str, str], set[str]] = {}
    for grant in grants:
        cells.setdefault((grant.role, grant.relation, grant.privilege), set()).add(grant.tenant)
    return tuple(
        MatrixCell(role, relation, privilege, tuple(sorted(tenants)))
        for (role, relation, privilege), tenants in sorted(cells.items())
    )


def evaluate(
    relations: Iterable[Relation],
    grants: Iterable[Grant],
    requirements: Iterable[Requirement],
) -> PermissionReport:
    """Compare granted access with required access and report least-privilege gaps."""
    index = _index_relations(relations)
    granted = _validated(grants, Grant, index)
    required = _validated(requirements, Requirement, index)

    findings: list[Finding] = []
    for requirement in required:
        if not any(_covers(grant, requirement) for grant in granted):
            findings.append(
                Finding(
                    "error", "missing", requirement, f"missing grant: {requirement.describe()}"
                )
            )

    for grant in granted:
        relation = index[grant.relation]
        if relation.kind == "view" and grant.privilege == "write":
            findings.append(
                Finding(
                    "error", "write_on_view", grant, f"write granted on view: {grant.describe()}"
                )
            )
            continue
        if grant.tenant != ALL_TENANTS and Grant(
            grant.role, grant.relation, grant.privilege, ALL_TENANTS
        ) in granted:
            findings.append(
                Finding(
                    "warning",
                    "redundant",
                    grant,
                    f"already covered by an all-tenant grant: {grant.describe()}",
                )
            )
            continue
        served = sorted(r.tenant for r in required if _covers(grant, r))
        if not served:
            findings.append(Finding("warning", "unused", grant, f"unused grant: {grant.describe()}"))
        elif (
            grant.tenant == ALL_TENANTS
            and relation.tenant_partitioned
            and ALL_TENANTS not in served
        ):
            findings.append(
                Finding(
                    "warning",
                    "overbroad_tenant",
                    grant,
                    f"narrow {grant.describe()} to tenants: {', '.join(served)}",
                )
            )

    findings.sort(key=Finding.sort_key)
    return PermissionReport(matrix=_build_matrix(granted), findings=tuple(findings))
