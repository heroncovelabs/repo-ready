"""Compute the runnable frontier of a swarm of dependent work cards.

A :class:`Card` names one unit of work (for example a Graded job against a
public repo or a private repo) and the ids of the cards it depends on.  Given
which cards are completed, in flight and blocked, :func:`resolve_frontier`
classifies every remaining pending card:

* ``runnable`` -- every dependency is completed, so the card can start now;
* ``waiting`` -- some dependency is still pending or in flight;
* ``stalled`` -- some direct or transitive dependency is blocked, so the card
  cannot progress until the blocker is cleared.

Invalid input raises :class:`CardDependencyError`: empty or duplicate ids,
unknown or self dependencies, dependency cycles, states naming unknown cards,
a card in more than one state, and a completed or in-flight card whose
dependencies are not all completed.  All results are sorted tuples, so the
output is deterministic regardless of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass


class CardDependencyError(ValueError):
    """Raised for malformed cards, dependency graphs or card states."""


@dataclass(frozen=True)
class Card:
    """A unit of work and the ids of the cards it depends on.

    ``depends_on`` is normalized to a sorted, de-duplicated tuple.
    """

    card_id: str
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_id(self.card_id, "card_id")
        if isinstance(self.depends_on, str):
            raise CardDependencyError(
                f"card {self.card_id!r}: depends_on must be a sequence of ids"
            )
        try:
            deps = tuple(self.depends_on)
        except TypeError:
            raise CardDependencyError(
                f"card {self.card_id!r}: depends_on must be a sequence of ids"
            ) from None
        for dep in deps:
            _check_id(dep, f"card {self.card_id!r} dependency")
        if self.card_id in deps:
            raise CardDependencyError(f"card {self.card_id!r} depends on itself")
        object.__setattr__(self, "depends_on", tuple(sorted(set(deps))))


@dataclass(frozen=True)
class Frontier:
    """Classification of every card by state, each tuple sorted by id."""

    runnable: tuple[str, ...]
    waiting: tuple[str, ...]
    stalled: tuple[str, ...]
    in_flight: tuple[str, ...]
    blocked: tuple[str, ...]
    completed: tuple[str, ...]

    @property
    def is_done(self) -> bool:
        """True when every card is completed."""
        return not (
            self.runnable or self.waiting or self.stalled or self.in_flight or self.blocked
        )


def resolve_frontier(
    cards: Iterable[Card],
    *,
    completed: Iterable[str] = (),
    in_flight: Iterable[str] = (),
    blocked: Iterable[str] = (),
) -> Frontier:
    """Return the runnable frontier and the state of every other card."""
    graph = _build_graph(cards)
    states = {
        "completed": _id_set(completed, "completed"),
        "in_flight": _id_set(in_flight, "in_flight"),
        "blocked": _id_set(blocked, "blocked"),
    }
    seen: dict[str, str] = {}
    for state, ids in states.items():
        for card_id in sorted(ids):
            if card_id not in graph:
                raise CardDependencyError(f"{state} names unknown card {card_id!r}")
            if card_id in seen:
                raise CardDependencyError(
                    f"card {card_id!r} is both {seen[card_id]} and {state}"
                )
            seen[card_id] = state

    done = states["completed"]
    for state in ("completed", "in_flight"):
        for card_id in sorted(states[state]):
            missing = [dep for dep in graph[card_id] if dep not in done]
            if missing:
                raise CardDependencyError(
                    f"{state} card {card_id!r} has incomplete dependencies: "
                    + ", ".join(missing)
                )

    stalled_memo: dict[str, bool] = {}

    def is_stalled(card_id: str) -> bool:
        if card_id not in stalled_memo:
            stalled_memo[card_id] = any(
                dep in states["blocked"] or (dep not in done and is_stalled(dep))
                for dep in graph[card_id]
            )
        return stalled_memo[card_id]

    runnable: list[str] = []
    waiting: list[str] = []
    stalled: list[str] = []
    for card_id in _topological_order(graph):
        if card_id in seen:
            continue
        if is_stalled(card_id):
            stalled.append(card_id)
        elif all(dep in done for dep in graph[card_id]):
            runnable.append(card_id)
        else:
            waiting.append(card_id)

    return Frontier(
        runnable=tuple(sorted(runnable)),
        waiting=tuple(sorted(waiting)),
        stalled=tuple(sorted(stalled)),
        in_flight=tuple(sorted(states["in_flight"])),
        blocked=tuple(sorted(states["blocked"])),
        completed=tuple(sorted(done)),
    )


def runnable_cards(
    cards: Iterable[Card],
    *,
    completed: Iterable[str] = (),
    in_flight: Iterable[str] = (),
    blocked: Iterable[str] = (),
) -> tuple[str, ...]:
    """Return the sorted ids of cards that can start now."""
    return resolve_frontier(
        cards, completed=completed, in_flight=in_flight, blocked=blocked
    ).runnable


def _check_id(value: object, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise CardDependencyError(f"{label} must be a non-empty string, got {value!r}")


def _id_set(ids: Iterable[str], label: str) -> frozenset[str]:
    if isinstance(ids, str):
        raise CardDependencyError(f"{label} must be a collection of ids, not a string")
    try:
        values = tuple(ids)
    except TypeError:
        raise CardDependencyError(f"{label} must be a collection of ids") from None
    for value in values:
        _check_id(value, f"{label} entry")
    return frozenset(values)


def _build_graph(cards: Iterable[Card]) -> dict[str, tuple[str, ...]]:
    graph: dict[str, tuple[str, ...]] = {}
    for card in cards:
        if not isinstance(card, Card):
            raise CardDependencyError(f"expected a Card, got {type(card).__name__}")
        if card.card_id in graph:
            raise CardDependencyError(f"duplicate card id {card.card_id!r}")
        graph[card.card_id] = card.depends_on
    for card_id in sorted(graph):
        for dep in graph[card_id]:
            if dep not in graph:
                raise CardDependencyError(
                    f"card {card_id!r} depends on unknown card {dep!r}"
                )
    _topological_order(graph)
    return graph


def _topological_order(graph: Mapping[str, tuple[str, ...]]) -> list[str]:
    """Return card ids dependencies-first, raising on a cycle."""
    remaining = {card_id: len(deps) for card_id, deps in graph.items()}
    dependents: dict[str, list[str]] = {card_id: [] for card_id in graph}
    for card_id, deps in graph.items():
        for dep in deps:
            dependents[dep].append(card_id)
    ready = sorted(card_id for card_id, count in remaining.items() if count == 0)
    order: list[str] = []
    while ready:
        card_id = ready.pop(0)
        order.append(card_id)
        for dependent in sorted(dependents[card_id]):
            remaining[dependent] -= 1
            if remaining[dependent] == 0:
                ready.append(dependent)
        ready.sort()
    if len(order) != len(graph):
        cyclic = sorted(card_id for card_id, count in remaining.items() if count > 0)
        raise CardDependencyError("dependency cycle among cards: " + ", ".join(cyclic))
    return order
