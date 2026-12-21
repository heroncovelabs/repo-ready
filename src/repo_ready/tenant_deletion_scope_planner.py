"""Plan the full deletion scope for offboarding one tenant across every store.

Pure standard library.  :func:`plan_tenant_deletion` never connects to a
database, cache, version-control host or object store: the caller injects the
inventory it already holds and receives a deterministic, ordered plan of
deletion targets, for example::

    plan = plan_tenant_deletion(
        "acme",
        tables=[
            {"name": "orders", "tenant_column": "tenant_id"},
            {"name": "order_items", "tenant_column": "tenant_id",
             "depends_on": ["orders"]},
            {"name": "currencies"},
        ],
        caches=[{"name": "session-cache", "key_pattern": "t:{tenant_id}:*"}],
        branches=["main", "tenant/acme/import", "tenant/acme2/import"],
        buckets=[{"bucket": "uploads", "prefix": "tenants/{tenant_id}"}],
    )

Stores and targets
------------------
``tables`` (primary DB)
    Each item needs ``name``; ``tenant_column`` names the column holding the
    tenant id and ``depends_on`` lists the tables this table references.
    Tables without a ``tenant_column`` are shared and reported in
    ``skipped_tables`` instead of being deleted.  Tenant-scoped tables are
    ordered so that a table is deleted before every table it depends on
    (children before parents); ties are broken by name.
``caches`` (read caches)
    Each item needs ``name`` and a ``key_pattern`` containing the
    ``{tenant_id}`` placeholder.  A pattern without the placeholder would
    evict every tenant's keys and is rejected.
``branches`` (staging branches)
    Branch names that currently exist.  A branch is in scope when it starts
    with ``branch_prefix`` (default ``tenant/{tenant_id}/``) after the
    placeholder is filled in.
``buckets`` (object store)
    Each item needs ``bucket`` and a ``prefix`` containing ``{tenant_id}``.
    The filled prefix always ends with ``/`` so that tenant ``acme`` never
    matches objects of tenant ``acme2``.

Targets are emitted in phase order: staging branches, primary DB tables,
read caches (after the rows so a cache miss cannot refill deleted data) and
finally object-store prefixes.  Within each phase the order is stable and
independent of input order.

Invalid input raises :class:`TypeError` for wrong types and
:class:`ValueError` for bad values: a tenant id outside
``[A-Za-z0-9][A-Za-z0-9_.-]{0,63}``, blank or duplicate names, a missing
placeholder, an unknown dependency or a dependency cycle.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DeletionScopePlan",
    "DeletionTarget",
    "PHASES",
    "plan_tenant_deletion",
    "render_plan_markdown",
]

PLACEHOLDER = "{tenant_id}"
DEFAULT_BRANCH_PREFIX = "tenant/{tenant_id}/"
PHASES = ("staging_branch", "primary_db", "read_cache", "object_store")
SIGNATURE = "The Ormas team"

_TENANT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class DeletionTarget:
    """One resource to delete, with the selector limiting it to the tenant."""

    store: str
    resource: str
    action: str
    selector: str

    def to_dict(self) -> dict[str, str]:
        return {
            "store": self.store,
            "resource": self.resource,
            "action": self.action,
            "selector": self.selector,
        }


@dataclass(frozen=True)
class DeletionScopePlan:
    """Ordered deletion targets for one tenant plus the shared tables left alone."""

    tenant_id: str
    targets: tuple[DeletionTarget, ...]
    skipped_tables: tuple[str, ...]

    def targets_for(self, store: str) -> tuple[DeletionTarget, ...]:
        if store not in PHASES:
            raise ValueError(f"unknown store {store!r}; expected one of {PHASES}")
        return tuple(t for t in self.targets if t.store == store)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "targets": [t.to_dict() for t in self.targets],
            "skipped_tables": list(self.skipped_tables),
            "counts": {store: len(self.targets_for(store)) for store in PHASES},
        }


def plan_tenant_deletion(
    tenant_id: str,
    *,
    tables: Iterable[Mapping[str, Any]] = (),
    caches: Iterable[Mapping[str, Any]] = (),
    branches: Iterable[str] = (),
    buckets: Iterable[Mapping[str, Any]] = (),
    branch_prefix: str = DEFAULT_BRANCH_PREFIX,
) -> DeletionScopePlan:
    """Return the deterministic deletion plan for ``tenant_id``."""
    tenant = _validate_tenant_id(tenant_id)
    table_targets, skipped = _plan_tables(tenant, _as_list(tables, "tables"))
    targets = (
        _plan_branches(tenant, _as_list(branches, "branches"), branch_prefix)
        + table_targets
        + _plan_caches(tenant, _as_list(caches, "caches"))
        + _plan_buckets(tenant, _as_list(buckets, "buckets"))
    )
    return DeletionScopePlan(tenant, tuple(targets), tuple(skipped))


def render_plan_markdown(plan: DeletionScopePlan) -> str:
    """Render ``plan`` as a Markdown checklist signed by the team."""
    lines = [f"# Tenant deletion scope: `{plan.tenant_id}`", ""]
    for store in PHASES:
        lines.append(f"## {store}")
        targets = plan.targets_for(store)
        if not targets:
            lines.append("- nothing in scope")
        for target in targets:
            lines.append(
                f"- [ ] {target.action} `{target.resource}` where `{target.selector}`"
            )
        lines.append("")
    if plan.skipped_tables:
        lines.append("## shared tables (not deleted)")
        lines.extend(f"- `{name}`" for name in plan.skipped_tables)
        lines.append("")
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines) + "\n"


def _validate_tenant_id(tenant_id: object) -> str:
    if not isinstance(tenant_id, str):
        raise TypeError(f"tenant_id must be a str, got {type(tenant_id).__name__}")
    if not _TENANT_ID_RE.fullmatch(tenant_id):
        raise ValueError(f"invalid tenant_id {tenant_id!r}")
    return tenant_id


def _as_list(items: object, label: str) -> list[Any]:
    if isinstance(items, (str, bytes, Mapping)) or not isinstance(items, Iterable):
        raise TypeError(f"{label} must be an iterable of items")
    return list(items)


def _require_mapping(item: object, label: str) -> Mapping[str, Any]:
    if not isinstance(item, Mapping):
        raise TypeError(f"{label} entries must be mappings, got {type(item).__name__}")
    return item


def _require_text(item: Mapping[str, Any], key: str, label: str) -> str:
    value = item.get(key)
    if not isinstance(value, str):
        raise TypeError(f"{label} entry needs a str {key!r}")
    value = value.strip()
    if not value:
        raise ValueError(f"{label} entry has a blank {key!r}")
    return value


def _fill(template: str, tenant: str, label: str) -> str:
    if PLACEHOLDER not in template:
        raise ValueError(f"{label} {template!r} must contain {PLACEHOLDER}")
    return template.replace(PLACEHOLDER, tenant)


def _check_unique(names: Sequence[str], label: str) -> None:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ValueError(f"duplicate {label} {name!r}")
        seen.add(name)


def _plan_tables(
    tenant: str, tables: list[Any]
) -> tuple[list[DeletionTarget], list[str]]:
    columns: dict[str, str | None] = {}
    depends: dict[str, set[str]] = {}
    for raw in tables:
        item = _require_mapping(raw, "tables")
        name = _require_text(item, "name", "tables")
        if name in columns:
            raise ValueError(f"duplicate table {name!r}")
        column = item.get("tenant_column")
        if column is not None:
            column = _require_text(item, "tenant_column", "tables")
            if not _IDENTIFIER_RE.fullmatch(column):
                raise ValueError(f"invalid tenant_column {column!r} on {name!r}")
        deps = item.get("depends_on", ())
        if isinstance(deps, str) or not isinstance(deps, Iterable):
            raise TypeError(f"depends_on of {name!r} must be a list of table names")
        deps = tuple(deps)
        if not all(isinstance(dep, str) for dep in deps):
            raise TypeError(f"depends_on of {name!r} must hold only str names")
        columns[name] = column
        depends[name] = {dep.strip() for dep in deps}

    for name, deps in depends.items():
        unknown = sorted(deps - columns.keys())
        if unknown:
            raise ValueError(f"table {name!r} depends on unknown tables {unknown}")
        if name in deps:
            raise ValueError(f"table {name!r} depends on itself")

    targets = [
        DeletionTarget(
            "primary_db", name, "delete_rows", f"{columns[name]} = '{tenant}'"
        )
        for name in _children_first(depends)
        if columns[name] is not None
    ]
    skipped = sorted(name for name, column in columns.items() if column is None)
    return targets, skipped


def _children_first(depends: Mapping[str, set[str]]) -> list[str]:
    """Order tables so each comes before every table it depends on."""
    dependents: dict[str, int] = {name: 0 for name in depends}
    for deps in depends.values():
        for dep in deps:
            dependents[dep] += 1
    ready = sorted(name for name, count in dependents.items() if count == 0)
    order: list[str] = []
    while ready:
        name = ready.pop(0)
        order.append(name)
        for dep in sorted(depends[name]):
            dependents[dep] -= 1
            if dependents[dep] == 0:
                ready.append(dep)
        ready.sort()
    if len(order) != len(depends):
        cyclic = sorted(set(depends) - set(order))
        raise ValueError(f"table dependency cycle among {cyclic}")
    return order


def _plan_caches(tenant: str, caches: list[Any]) -> list[DeletionTarget]:
    entries = []
    for raw in caches:
        item = _require_mapping(raw, "caches")
        name = _require_text(item, "name", "caches")
        pattern = _require_text(item, "key_pattern", "caches")
        entries.append((name, _fill(pattern, tenant, "key_pattern")))
    _check_unique([name for name, _ in entries], "cache")
    return [
        DeletionTarget("read_cache", name, "evict_keys", pattern)
        for name, pattern in sorted(entries)
    ]


def _plan_branches(
    tenant: str, branches: list[Any], branch_prefix: str
) -> list[DeletionTarget]:
    if not isinstance(branch_prefix, str):
        raise TypeError("branch_prefix must be a str")
    prefix = _fill(branch_prefix.strip(), tenant, "branch_prefix")
    names = []
    for branch in branches:
        if not isinstance(branch, str):
            raise TypeError(f"branch names must be str, got {type(branch).__name__}")
        if not branch.strip():
            raise ValueError("branch names must not be blank")
        names.append(branch.strip())
    return [
        DeletionTarget("staging_branch", name, "delete_branch", prefix)
        for name in sorted(set(names))
        if name.startswith(prefix)
    ]


def _plan_buckets(tenant: str, buckets: list[Any]) -> list[DeletionTarget]:
    entries = []
    for raw in buckets:
        item = _require_mapping(raw, "buckets")
        bucket = _require_text(item, "bucket", "buckets")
        prefix = _fill(_require_text(item, "prefix", "buckets"), tenant, "prefix")
        prefix = prefix.strip("/") + "/"
        entries.append((bucket, prefix))
    _check_unique([f"{bucket}/{prefix}" for bucket, prefix in entries], "bucket prefix")
    return [
        DeletionTarget("object_store", bucket, "delete_prefix", prefix)
        for bucket, prefix in sorted(entries)
    ]
