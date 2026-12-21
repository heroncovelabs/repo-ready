"""Score backlog cards by milestone alignment, blocker unlock count and scope.

Inputs
------
Each :class:`BacklogCard` names a card, the milestone it belongs to (if any),
the ids of the cards it blocks, and its estimated scope in positive integer
points.  Cards may come from a public repo or a private repo backlog; the
scorer only looks at the fields above.  Target milestones are given in
priority order, most important first.

Model
-----
For a backlog with ``n`` target milestones::

    alignment    = n - index(card.milestone)   # 0 when not a target milestone
    unlock_count = number of cards transitively blocked by the card
    score        = milestone_weight * alignment
                   + unlock_weight * unlock_count
                   - scope_weight * scope_points

Results are ranked by score (descending), then alignment (descending), unlock
count (descending), scope (ascending) and card id (ascending), so the order
is fully deterministic.  All arithmetic is integer.  Blocker cycles, unknown
blocked ids and malformed values raise ``ValueError`` or ``TypeError``.
Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "BacklogCard",
    "ScoredCard",
    "ScoringWeights",
    "render_priority_markdown",
    "score_backlog",
]

SIGNATURE = "The Ormas team"


def _check_text(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must not be blank")
    return value


def _check_count(name: str, value: object, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


@dataclass(frozen=True)
class BacklogCard:
    """One backlog card.

    ``blocks`` lists the ids of cards that cannot start until this card is
    done.  Any iterable of strings is accepted and stored as a tuple.
    """

    card_id: str
    scope_points: int
    milestone: str | None = None
    blocks: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_text("card_id", self.card_id)
        _check_count("scope_points", self.scope_points, minimum=1)
        if self.milestone is not None:
            _check_text("milestone", self.milestone)
        if isinstance(self.blocks, str):
            raise TypeError("blocks must be an iterable of card ids, not a str")
        blocks = tuple(self.blocks)
        for blocked in blocks:
            _check_text("blocked card id", blocked)
        if len(set(blocks)) != len(blocks):
            raise ValueError(f"card {self.card_id!r} lists a blocked card more than once")
        if self.card_id in blocks:
            raise ValueError(f"card {self.card_id!r} must not block itself")
        object.__setattr__(self, "blocks", blocks)


@dataclass(frozen=True)
class ScoringWeights:
    """Non-negative integer weights for each scoring factor."""

    milestone_weight: int = 10
    unlock_weight: int = 5
    scope_weight: int = 1

    def __post_init__(self) -> None:
        for name in ("milestone_weight", "unlock_weight", "scope_weight"):
            _check_count(name, getattr(self, name), minimum=0)


@dataclass(frozen=True)
class ScoredCard:
    """A card with its factor values, total score and 1-based rank."""

    rank: int
    card_id: str
    milestone: str | None
    alignment: int
    unlock_count: int
    scope_points: int
    score: int

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dict."""
        return {
            "rank": self.rank,
            "card_id": self.card_id,
            "milestone": self.milestone,
            "alignment": self.alignment,
            "unlock_count": self.unlock_count,
            "scope_points": self.scope_points,
            "score": self.score,
        }


def _check_milestones(target_milestones: Sequence[str]) -> dict[str, int]:
    if isinstance(target_milestones, str):
        raise TypeError("target_milestones must be a sequence of str, not a str")
    milestones = list(target_milestones)
    alignment: dict[str, int] = {}
    for index, milestone in enumerate(milestones):
        _check_text("target milestone", milestone)
        if milestone in alignment:
            raise ValueError(f"duplicate target milestone {milestone!r}")
        alignment[milestone] = len(milestones) - index
    return alignment


def _index_cards(cards: Iterable[BacklogCard]) -> dict[str, BacklogCard]:
    by_id: dict[str, BacklogCard] = {}
    for card in cards:
        if not isinstance(card, BacklogCard):
            raise TypeError(f"expected BacklogCard, got {type(card).__name__}")
        if card.card_id in by_id:
            raise ValueError(f"duplicate card id {card.card_id!r}")
        by_id[card.card_id] = card
    for card in by_id.values():
        for blocked in card.blocks:
            if blocked not in by_id:
                raise ValueError(f"card {card.card_id!r} blocks unknown card {blocked!r}")
    return by_id


def _unlock_counts(by_id: dict[str, BacklogCard]) -> dict[str, int]:
    """Return the transitive blocked-card count per card; reject cycles."""
    unlocked: dict[str, frozenset[str]] = {}
    in_progress: set[str] = set()

    def visit(card_id: str, path: tuple[str, ...]) -> frozenset[str]:
        if card_id in unlocked:
            return unlocked[card_id]
        if card_id in in_progress:
            cycle = " -> ".join(path[path.index(card_id):] + (card_id,))
            raise ValueError(f"blocker cycle detected: {cycle}")
        in_progress.add(card_id)
        reached: set[str] = set()
        for blocked in by_id[card_id].blocks:
            reached.add(blocked)
            reached.update(visit(blocked, path + (card_id,)))
        in_progress.discard(card_id)
        unlocked[card_id] = frozenset(reached)
        return unlocked[card_id]

    for card_id in sorted(by_id):
        visit(card_id, ())
    return {card_id: len(reached) for card_id, reached in unlocked.items()}


def score_backlog(
    cards: Iterable[BacklogCard],
    target_milestones: Sequence[str] = (),
    weights: ScoringWeights | None = None,
) -> list[ScoredCard]:
    """Return ``cards`` scored and ranked, highest priority first."""
    weights = ScoringWeights() if weights is None else weights
    if not isinstance(weights, ScoringWeights):
        raise TypeError(f"weights must be ScoringWeights, got {type(weights).__name__}")
    alignment_by_milestone = _check_milestones(target_milestones)
    by_id = _index_cards(cards)
    unlock_counts = _unlock_counts(by_id)

    rows = []
    for card in by_id.values():
        alignment = alignment_by_milestone.get(card.milestone, 0) if card.milestone else 0
        unlock_count = unlock_counts[card.card_id]
        score = (
            weights.milestone_weight * alignment
            + weights.unlock_weight * unlock_count
            - weights.scope_weight * card.scope_points
        )
        rows.append((card, alignment, unlock_count, score))
    rows.sort(key=lambda row: (-row[3], -row[1], -row[2], row[0].scope_points, row[0].card_id))

    return [
        ScoredCard(
            rank=rank,
            card_id=card.card_id,
            milestone=card.milestone,
            alignment=alignment,
            unlock_count=unlock_count,
            scope_points=card.scope_points,
            score=score,
        )
        for rank, (card, alignment, unlock_count, score) in enumerate(rows, start=1)
    ]


def render_priority_markdown(scored: Sequence[ScoredCard]) -> str:
    """Render ranked cards as a Markdown table ending with a newline."""
    lines = [
        "# Backlog priority",
        "",
        "| Rank | Card | Milestone | Alignment | Unlocks | Scope | Score |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in scored:
        milestone = row.milestone if row.milestone is not None else "-"
        lines.append(
            f"| {row.rank} | {row.card_id} | {milestone} | {row.alignment} "
            f"| {row.unlock_count} | {row.scope_points} | {row.score} |"
        )
    if not scored:
        lines.append("| - | (no cards) | - | - | - | - | - |")
    lines.extend(["", f"_{SIGNATURE}_", ""])
    return "\n".join(lines)
