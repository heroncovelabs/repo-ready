"""Rank backlog cards per milestone for Graded delivery.

Each card is scored on three axes, each normalised to ``0.0``-``1.0``:

* business impact: an integer from 1 to 5, mapped linearly;
* verification determinism: ``deterministic`` (1.0), ``partial`` (0.5) or
  ``manual`` (0.0), describing how reliably an acceptance check can verify it;
* file-scope independence: the share of the card's files that no other card
  in the same milestone touches, so disjoint cards can be delivered in
  parallel without conflicts.

The weighted sum is reported on a 0-100 scale. Cards are ordered by their
milestone's position in the given milestone list, then by descending score,
then by card id, so the ranking is fully deterministic. A card is flagged as
Graded-ready when it is deterministically verifiable and fully independent.

Every card also records whether it targets a public repo or a private repo;
visibility is reported but does not affect the score.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
VISIBILITIES = frozenset({PUBLIC_REPO, PRIVATE_REPO})

VERIFICATION_SCORES: Mapping[str, float] = {
    "deterministic": 1.0,
    "partial": 0.5,
    "manual": 0.0,
}

IMPACT_MIN = 1
IMPACT_MAX = 5

IMPACT_WEIGHT = 0.5
DETERMINISM_WEIGHT = 0.3
INDEPENDENCE_WEIGHT = 0.2

SIGNATURE = "The Ormas team"


class TriageError(ValueError):
    """Raised when backlog cards or milestones are invalid."""


@dataclass(frozen=True)
class BacklogCard:
    """One backlog card; ``files`` are normalised repository-relative paths."""

    card_id: str
    title: str
    milestone: str
    impact: int
    verification: str
    files: tuple[str, ...]
    visibility: str = PUBLIC_REPO

    def __post_init__(self) -> None:
        for name in ("card_id", "title", "milestone"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise TriageError(f"card {self.card_id!r}: {name} must be a non-empty string")
        if (
            isinstance(self.impact, bool)
            or not isinstance(self.impact, int)
            or not IMPACT_MIN <= self.impact <= IMPACT_MAX
        ):
            raise TriageError(
                f"card {self.card_id!r}: impact must be an integer from "
                f"{IMPACT_MIN} to {IMPACT_MAX}, got {self.impact!r}"
            )
        if self.verification not in VERIFICATION_SCORES:
            raise TriageError(
                f"card {self.card_id!r}: unknown verification {self.verification!r}"
            )
        if self.visibility not in VISIBILITIES:
            raise TriageError(f"card {self.card_id!r}: unknown visibility {self.visibility!r}")
        if not isinstance(self.files, tuple) or not self.files:
            raise TriageError(f"card {self.card_id!r}: files must be a non-empty tuple")
        normalised = tuple(_normalise_path(self.card_id, path) for path in self.files)
        object.__setattr__(self, "files", tuple(sorted(set(normalised))))


@dataclass(frozen=True)
class RankedCard:
    """A card with its axis scores, overall score and 1-based rank."""

    rank: int
    card: BacklogCard
    impact_score: float
    determinism_score: float
    independence_score: float
    score: float
    shared_files: tuple[str, ...]

    @property
    def graded_ready(self) -> bool:
        return self.card.verification == "deterministic" and not self.shared_files

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "card_id": self.card.card_id,
            "title": self.card.title,
            "milestone": self.card.milestone,
            "visibility": self.card.visibility,
            "impact_score": self.impact_score,
            "determinism_score": self.determinism_score,
            "independence_score": self.independence_score,
            "score": self.score,
            "shared_files": list(self.shared_files),
            "graded_ready": self.graded_ready,
        }


def card_from_dict(record: Mapping[str, object]) -> BacklogCard:
    """Build a card from a decoded JSON object, rejecting wrong field types."""
    if not isinstance(record, Mapping):
        raise TriageError("card record must be a mapping")
    missing = [
        key
        for key in ("id", "title", "milestone", "impact", "verification", "files")
        if key not in record
    ]
    if missing:
        raise TriageError(f"card record missing field(s): {', '.join(missing)}")
    files = record["files"]
    if isinstance(files, str) or not isinstance(files, (list, tuple)):
        raise TriageError(f"card {record['id']!r}: files must be a list of paths")
    return BacklogCard(
        card_id=record["id"],  # type: ignore[arg-type]
        title=record["title"],  # type: ignore[arg-type]
        milestone=record["milestone"],  # type: ignore[arg-type]
        impact=record["impact"],  # type: ignore[arg-type]
        verification=record["verification"],  # type: ignore[arg-type]
        files=tuple(files),
        visibility=record.get("visibility", PUBLIC_REPO),  # type: ignore[arg-type]
    )


def rank_backlog(cards: Iterable[BacklogCard], milestones: Sequence[str]) -> tuple[RankedCard, ...]:
    """Score and order cards by milestone position, score and card id."""
    if isinstance(milestones, str) or not milestones:
        raise TriageError("milestones must be a non-empty sequence of names")
    if len(set(milestones)) != len(milestones):
        raise TriageError("milestones must be unique")
    order = {name: index for index, name in enumerate(milestones)}

    cards = tuple(cards)
    seen_ids: set[str] = set()
    for card in cards:
        if card.card_id in seen_ids:
            raise TriageError(f"duplicate card id {card.card_id!r}")
        seen_ids.add(card.card_id)
        if card.milestone not in order:
            raise TriageError(f"card {card.card_id!r}: unknown milestone {card.milestone!r}")

    owners: dict[tuple[str, str], set[str]] = {}
    for card in cards:
        for path in card.files:
            owners.setdefault((card.milestone, path), set()).add(card.card_id)

    scored: list[tuple[int, float, str, RankedCard]] = []
    for card in cards:
        shared = tuple(p for p in card.files if len(owners[(card.milestone, p)]) > 1)
        impact = round((card.impact - IMPACT_MIN) / (IMPACT_MAX - IMPACT_MIN), 4)
        determinism = VERIFICATION_SCORES[card.verification]
        independence = round(1 - len(shared) / len(card.files), 4)
        score = round(
            100
            * (
                IMPACT_WEIGHT * impact
                + DETERMINISM_WEIGHT * determinism
                + INDEPENDENCE_WEIGHT * independence
            ),
            2,
        )
        entry = RankedCard(0, card, impact, determinism, independence, score, shared)
        scored.append((order[card.milestone], -score, card.card_id, entry))

    scored.sort(key=lambda item: item[:3])
    return tuple(
        replace(entry, rank=rank) for rank, (*_, entry) in enumerate(scored, start=1)
    )


def render_markdown(ranked: Sequence[RankedCard]) -> str:
    """Render the ranking as a Markdown table signed by the team."""
    lines = [
        "| Rank | Card | Milestone | Repo | Impact | Determinism | Independence "
        "| Score | Graded-ready |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in ranked:
        lines.append(
            f"| {r.rank} | {r.card.card_id}: {r.card.title} | {r.card.milestone} "
            f"| {r.card.visibility} | {r.impact_score:.2f} | {r.determinism_score:.2f} "
            f"| {r.independence_score:.2f} | {r.score:.2f} | {'yes' if r.graded_ready else 'no'} |"
        )
    lines.extend(["", f"-- {SIGNATURE}"])
    return "\n".join(lines) + "\n"


def _normalise_path(card_id: str, path: object) -> str:
    if not isinstance(path, str) or not path.strip():
        raise TriageError(f"card {card_id!r}: file paths must be non-empty strings")
    cleaned = path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if cleaned.startswith("/") or ".." in cleaned.split("/") or not cleaned:
        raise TriageError(f"card {card_id!r}: path {path!r} must be repository-relative")
    return cleaned
