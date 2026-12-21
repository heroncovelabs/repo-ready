"""Validate the links of a typed engineering-ontology graph.

An ontology is a collection of :class:`OntologyEntity` records.  Each entity
has a unique id, a kind (``"service"``, ``"module"``, ``"requirement"``...),
an optional parent, typed links to other entities, and a :class:`Provenance`
saying where the fact came from (a ``"public repo"`` or a ``"private repo"``)
and when it was recorded.

:func:`validate_ontology` reports every problem as a :class:`LinkIssue`:

- ``duplicate-id``: two entities share an id;
- ``dangling-parent`` / ``dangling-link``: a parent or link target that names
  no entity (referential integrity);
- ``link-kind-mismatch``: a link whose target kind is not allowed for its
  relation by the optional ``relation_rules``;
- ``parent-cycle``: a parent chain that loops back on itself, reported once
  per cycle on its smallest member;
- ``invalid-timestamp``: a provenance timestamp that is not ISO 8601 or has
  no UTC offset;
- ``future-timestamp``: a provenance timestamp later than ``now``.

Malformed input (wrong types, empty ids) raises ``TypeError`` or
``ValueError`` when the entity is built, so the validator only ever sees
well-typed records.  Issues are sorted by entity id, code, and detail, and the
clock is never read implicitly, so a report depends only on its arguments.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime

PROVENANCE_SOURCES = frozenset({"public repo", "private repo"})


@dataclass(frozen=True)
class Provenance:
    """Where an entity was observed and when (ISO 8601 with a UTC offset)."""

    source: str
    recorded_at: str

    def __post_init__(self) -> None:
        if self.source not in PROVENANCE_SOURCES:
            raise ValueError(
                f"provenance source must be one of {sorted(PROVENANCE_SOURCES)}, "
                f"got {self.source!r}"
            )
        if not isinstance(self.recorded_at, str):
            raise TypeError("provenance recorded_at must be a string")


@dataclass(frozen=True)
class OntologyLink:
    """A typed edge from the owning entity to ``target``."""

    relation: str
    target: str

    def __post_init__(self) -> None:
        _require_name("link relation", self.relation)
        _require_name("link target", self.target)


@dataclass(frozen=True)
class OntologyEntity:
    """One node of the ontology graph."""

    entity_id: str
    kind: str
    provenance: Provenance
    parent_id: str | None = None
    links: tuple[OntologyLink, ...] = ()

    def __post_init__(self) -> None:
        _require_name("entity id", self.entity_id)
        _require_name("entity kind", self.kind)
        if self.parent_id is not None:
            _require_name("parent id", self.parent_id)
        if not isinstance(self.provenance, Provenance):
            raise TypeError("provenance must be a Provenance")
        if not isinstance(self.links, tuple) or not all(
            isinstance(link, OntologyLink) for link in self.links
        ):
            raise TypeError("links must be a tuple of OntologyLink")


@dataclass(frozen=True, order=True)
class LinkIssue:
    """A single validation finding, attached to the entity it was found on."""

    entity_id: str
    code: str
    detail: str


@dataclass(frozen=True)
class LinkValidationReport:
    """Every issue found in an ontology, sorted deterministically."""

    entity_count: int
    issues: tuple[LinkIssue, ...] = field(default=())

    @property
    def is_valid(self) -> bool:
        """True when no issue was found."""
        return not self.issues

    def codes(self) -> tuple[str, ...]:
        """Distinct issue codes, sorted."""
        return tuple(sorted({issue.code for issue in self.issues}))


def entity_from_mapping(record: Mapping[str, object]) -> OntologyEntity:
    """Build an entity from a JSON-style record.

    Expected keys: ``id``, ``kind``, ``provenance`` (``source`` and
    ``recorded_at``), and optionally ``parent`` and ``links`` (a list of
    ``relation`` / ``target`` records).  Raises ``TypeError`` or
    ``ValueError`` when the record is malformed.
    """
    if not isinstance(record, Mapping):
        raise TypeError("entity record must be a mapping")
    provenance = record.get("provenance")
    if not isinstance(provenance, Mapping):
        raise TypeError("entity provenance must be a mapping")
    raw_links = record.get("links", ())
    if isinstance(raw_links, (str, bytes)) or not isinstance(raw_links, Iterable):
        raise TypeError("entity links must be a list of mappings")
    links: list[OntologyLink] = []
    for raw in raw_links:
        if not isinstance(raw, Mapping):
            raise TypeError("each link must be a mapping")
        links.append(
            OntologyLink(
                relation=raw.get("relation"),  # type: ignore[arg-type]
                target=raw.get("target"),  # type: ignore[arg-type]
            )
        )
    return OntologyEntity(
        entity_id=record.get("id"),  # type: ignore[arg-type]
        kind=record.get("kind"),  # type: ignore[arg-type]
        provenance=Provenance(
            source=provenance.get("source"),  # type: ignore[arg-type]
            recorded_at=provenance.get("recorded_at"),  # type: ignore[arg-type]
        ),
        parent_id=record.get("parent"),  # type: ignore[arg-type]
        links=tuple(links),
    )


def validate_ontology(
    entities: Iterable[OntologyEntity],
    *,
    relation_rules: Mapping[str, Iterable[str]] | None = None,
    now: datetime | None = None,
) -> LinkValidationReport:
    """Check referential integrity, parent chains, and provenance timestamps.

    ``relation_rules`` maps a relation name to the target kinds it may point
    at; relations without a rule accept any kind.  ``now`` must carry a UTC
    offset; when it is ``None`` the future-timestamp check is skipped.  When
    ids are duplicated, the first entity with that id is used for lookups.
    """
    if now is not None and now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    rules = _normalize_rules(relation_rules)

    ordered = list(entities)
    for entity in ordered:
        if not isinstance(entity, OntologyEntity):
            raise TypeError("entities must be OntologyEntity instances")

    by_id: dict[str, OntologyEntity] = {}
    issues: list[LinkIssue] = []
    for entity in ordered:
        if entity.entity_id in by_id:
            issues.append(LinkIssue(entity.entity_id, "duplicate-id", "id is defined more than once"))
        else:
            by_id[entity.entity_id] = entity

    for entity in ordered:
        issues.extend(_reference_issues(entity, by_id, rules))
        issues.extend(_timestamp_issues(entity, now))
    issues.extend(_cycle_issues(by_id))

    return LinkValidationReport(entity_count=len(ordered), issues=tuple(sorted(set(issues))))


def _require_name(label: str, value: object) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    if not value.strip():
        raise ValueError(f"{label} must not be empty")


def _normalize_rules(
    relation_rules: Mapping[str, Iterable[str]] | None,
) -> dict[str, frozenset[str]]:
    if relation_rules is None:
        return {}
    rules: dict[str, frozenset[str]] = {}
    for relation, kinds in relation_rules.items():
        _require_name("rule relation", relation)
        if isinstance(kinds, str):
            raise TypeError("allowed kinds must be a collection of strings, not a string")
        allowed = frozenset(kinds)
        for kind in allowed:
            _require_name("allowed kind", kind)
        rules[relation] = allowed
    return rules


def _reference_issues(
    entity: OntologyEntity,
    by_id: Mapping[str, OntologyEntity],
    rules: Mapping[str, frozenset[str]],
) -> list[LinkIssue]:
    issues: list[LinkIssue] = []
    if entity.parent_id is not None and entity.parent_id not in by_id:
        issues.append(
            LinkIssue(entity.entity_id, "dangling-parent", f"parent {entity.parent_id!r} does not exist")
        )
    for link in entity.links:
        target = by_id.get(link.target)
        if target is None:
            issues.append(
                LinkIssue(
                    entity.entity_id,
                    "dangling-link",
                    f"{link.relation} -> {link.target!r} does not exist",
                )
            )
            continue
        allowed = rules.get(link.relation)
        if allowed is not None and target.kind not in allowed:
            issues.append(
                LinkIssue(
                    entity.entity_id,
                    "link-kind-mismatch",
                    f"{link.relation} -> {link.target!r} has kind {target.kind!r}, "
                    f"expected one of {sorted(allowed)}",
                )
            )
    return issues


def _timestamp_issues(entity: OntologyEntity, now: datetime | None) -> list[LinkIssue]:
    raw = entity.provenance.recorded_at
    try:
        recorded = datetime.fromisoformat(raw)
    except ValueError:
        return [LinkIssue(entity.entity_id, "invalid-timestamp", f"{raw!r} is not ISO 8601")]
    if recorded.utcoffset() is None:
        return [LinkIssue(entity.entity_id, "invalid-timestamp", f"{raw!r} has no UTC offset")]
    if now is not None and recorded > now:
        return [LinkIssue(entity.entity_id, "future-timestamp", f"{raw!r} is after {now.isoformat()}")]
    return []


def _cycle_issues(by_id: Mapping[str, OntologyEntity]) -> list[LinkIssue]:
    issues: list[LinkIssue] = []
    finished: set[str] = set()
    for start in sorted(by_id):
        path: list[str] = []
        on_path: dict[str, int] = {}
        current: str | None = start
        while current is not None and current in by_id and current not in finished:
            if current in on_path:
                cycle = path[on_path[current]:]
                pivot = cycle.index(min(cycle))
                rotated = cycle[pivot:] + cycle[:pivot]
                chain = " -> ".join([*rotated, rotated[0]])
                issues.append(LinkIssue(rotated[0], "parent-cycle", f"parent chain loops: {chain}"))
                break
            on_path[current] = len(path)
            path.append(current)
            current = by_id[current].parent_id
        finished.update(path)
    return issues
