"""Track chronological decision records and the edges that supersede them.

Pure standard library.  :func:`build_supersession_graph` takes decision
records as mappings with:

- ``id``: unique decision identifier, required;
- ``title``: short summary, required;
- ``decided_on``: ISO date on which the decision took effect, required;
- ``supersedes``: identifiers of earlier decisions it replaces, optional;
- ``scope``: ``"public repo"`` or ``"private repo"``, defaults to
  ``"public repo"``.

Records are ordered chronologically (by date, then identifier) and every
``supersedes`` entry becomes a :class:`SupersessionEdge` that takes effect on
the successor's date.  A successor may not predate the decision it replaces,
may not replace itself, and supersession cycles are rejected.

:func:`active_at` answers which decisions were in force on a given date: a
decision is active once decided and until a successor dated on or before that
date replaces it.  :func:`resolve_active` follows the edges from one decision
to the decisions that stand in for it on a date.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date

__all__ = [
    "SCOPES",
    "DecisionGraph",
    "DecisionRecord",
    "SupersessionEdge",
    "active_at",
    "build_supersession_graph",
    "render_active_markdown",
    "resolve_active",
]

#: Allowed record scopes.
SCOPES = ("public repo", "private repo")

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class DecisionRecord:
    """One decision; ``decided_on`` is an ISO date string."""

    decision_id: str
    title: str
    decided_on: str
    supersedes: tuple[str, ...] = ()
    scope: str = "public repo"


@dataclass(frozen=True)
class SupersessionEdge:
    """``successor_id`` replaces ``superseded_id`` from ``effective_on``."""

    superseded_id: str
    successor_id: str
    effective_on: str


@dataclass(frozen=True)
class DecisionGraph:
    """Chronologically ordered records and their supersession edges."""

    records: tuple[DecisionRecord, ...]
    edges: tuple[SupersessionEdge, ...]

    def record(self, decision_id: str) -> DecisionRecord:
        """Return the record with ``decision_id`` or raise ``KeyError``."""
        for record in self.records:
            if record.decision_id == decision_id:
                return record
        raise KeyError(f"unknown decision id: {decision_id!r}")


def _parse_date(value: object, field: str) -> date:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be an ISO date string, got {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{field} is not a valid ISO date: {value!r}") from None


def _required_text(item: Mapping[str, object], key: str) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"decision {key} must be a non-empty string, got {value!r}")
    return value.strip()


def _parse_record(item: object) -> DecisionRecord:
    if not isinstance(item, Mapping):
        raise ValueError(f"decision record must be a mapping, got {item!r}")
    decision_id = _required_text(item, "id")
    title = _required_text(item, "title")
    decided_on = _parse_date(item.get("decided_on"), f"{decision_id} decided_on")

    raw_supersedes = item.get("supersedes", ())
    if isinstance(raw_supersedes, str) or not isinstance(raw_supersedes, Iterable):
        raise ValueError(f"{decision_id} supersedes must be a list of ids")
    supersedes: list[str] = []
    for target in raw_supersedes:
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"{decision_id} supersedes an invalid id: {target!r}")
        target = target.strip()
        if target == decision_id:
            raise ValueError(f"{decision_id} cannot supersede itself")
        if target not in supersedes:
            supersedes.append(target)

    scope = item.get("scope", "public repo")
    if scope not in SCOPES:
        raise ValueError(f"{decision_id} scope must be one of {SCOPES}, got {scope!r}")

    return DecisionRecord(
        decision_id=decision_id,
        title=title,
        decided_on=decided_on.isoformat(),
        supersedes=tuple(sorted(supersedes)),
        scope=str(scope),
    )


def _check_acyclic(records: Mapping[str, DecisionRecord]) -> None:
    visiting: set[str] = set()
    done: set[str] = set()

    def visit(decision_id: str) -> None:
        if decision_id in done:
            return
        if decision_id in visiting:
            raise ValueError(f"supersession cycle through {decision_id}")
        visiting.add(decision_id)
        for target in records[decision_id].supersedes:
            visit(target)
        visiting.discard(decision_id)
        done.add(decision_id)

    for decision_id in sorted(records):
        visit(decision_id)


def build_supersession_graph(items: Iterable[Mapping[str, object]]) -> DecisionGraph:
    """Validate decision records and build their supersession graph.

    Raises ``ValueError`` for malformed records, duplicate ids, edges to
    unknown decisions, successors that predate what they replace, and cycles.
    """
    by_id: dict[str, DecisionRecord] = {}
    for item in items:
        record = _parse_record(item)
        if record.decision_id in by_id:
            raise ValueError(f"duplicate decision id: {record.decision_id}")
        by_id[record.decision_id] = record

    edges: list[SupersessionEdge] = []
    for record in by_id.values():
        for target in record.supersedes:
            if target not in by_id:
                raise ValueError(
                    f"{record.decision_id} supersedes unknown decision {target}"
                )
            if record.decided_on < by_id[target].decided_on:
                raise ValueError(
                    f"{record.decision_id} ({record.decided_on}) predates "
                    f"{target} ({by_id[target].decided_on}) which it supersedes"
                )
            edges.append(SupersessionEdge(target, record.decision_id, record.decided_on))
    _check_acyclic(by_id)

    records = sorted(by_id.values(), key=lambda r: (r.decided_on, r.decision_id))
    edges.sort(key=lambda e: (e.effective_on, e.superseded_id, e.successor_id))
    return DecisionGraph(records=tuple(records), edges=tuple(edges))


def active_at(graph: DecisionGraph, on_iso: str) -> tuple[DecisionRecord, ...]:
    """Return the decisions in force on ``on_iso``, in chronological order."""
    on = _parse_date(on_iso, "on_iso").isoformat()
    superseded = {e.superseded_id for e in graph.edges if e.effective_on <= on}
    return tuple(
        r
        for r in graph.records
        if r.decided_on <= on and r.decision_id not in superseded
    )


def resolve_active(
    graph: DecisionGraph, decision_id: str, on_iso: str
) -> tuple[DecisionRecord, ...]:
    """Return the active decisions standing in for ``decision_id`` on ``on_iso``.

    The decision itself is returned when still active.  Otherwise the edges
    effective by ``on_iso`` are followed to every active successor.  An empty
    result means the decision was not yet made on that date.
    """
    on = _parse_date(on_iso, "on_iso").isoformat()
    if graph.record(decision_id).decided_on > on:
        return ()
    active = {r.decision_id for r in active_at(graph, on)}

    successors: dict[str, list[str]] = {}
    for edge in graph.edges:
        if edge.effective_on <= on:
            successors.setdefault(edge.superseded_id, []).append(edge.successor_id)

    found: set[str] = set()
    seen: set[str] = set()
    pending = [decision_id]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        if current in active:
            found.add(current)
        pending.extend(successors.get(current, ()))
    return tuple(r for r in graph.records if r.decision_id in found)


def render_active_markdown(graph: DecisionGraph, on_iso: str) -> str:
    """Render the decisions active on ``on_iso`` as a Markdown table."""
    on = _parse_date(on_iso, "on_iso").isoformat()
    lines = [
        f"## Decisions active on {on}",
        "",
        "| Decision | Title | Decided on | Scope | Supersedes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for record in active_at(graph, on):
        replaced = ", ".join(record.supersedes) or "-"
        lines.append(
            f"| {record.decision_id} | {record.title} | {record.decided_on} "
            f"| {record.scope} | {replaced} |"
        )
    lines.extend(["", f"— {SIGNATURE}", ""])
    return "\n".join(lines)
