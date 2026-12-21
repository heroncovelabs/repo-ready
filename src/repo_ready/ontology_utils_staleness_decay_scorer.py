"""Score architectural knowledge nodes by recency and code churn.

Each :class:`KnowledgeNode` is one fact in the architecture ontology (a
service boundary, an ownership claim, a data-flow edge, ...) together with how
long ago it was last verified and how much the code it describes has churned
since.  :func:`score_nodes` decays every node's base confidence with

* a recency factor ``0.5 ** (age_days / half_life_days)``, so confidence
  halves every ``half_life_days`` without re-verification, and
* a churn factor ``1 / (1 + churn_weight * churn_commits)``, so each commit
  touching the described code erodes trust a little more,

and grades the result as ``fresh``, ``aging`` or ``stale``.  Nodes come from a
"public repo" or a "private repo"; the report keeps that label per node and
counts nodes per grade.  Results are ordered least-confident first, ties
broken by node id, so the report is fully deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

REPO_VISIBILITIES = ("public repo", "private repo")
GRADES = ("fresh", "aging", "stale")


@dataclass(frozen=True)
class DecayConfig:
    """Tuning knobs for the decay model.

    ``half_life_days`` and ``churn_weight`` control the two decay factors;
    nodes scoring at least ``fresh_threshold`` are ``fresh``, at least
    ``stale_threshold`` are ``aging`` and anything lower is ``stale``.
    Invalid values raise ``TypeError`` or ``ValueError`` at construction time.
    """

    half_life_days: float = 90.0
    churn_weight: float = 0.05
    fresh_threshold: float = 0.7
    stale_threshold: float = 0.4

    def __post_init__(self) -> None:
        _check_number(self.half_life_days, "half_life_days")
        _check_number(self.churn_weight, "churn_weight")
        _check_number(self.fresh_threshold, "fresh_threshold")
        _check_number(self.stale_threshold, "stale_threshold")
        if self.half_life_days <= 0:
            raise ValueError("half_life_days must be positive")
        if self.churn_weight < 0:
            raise ValueError("churn_weight must be non-negative")
        if not 0.0 <= self.stale_threshold <= self.fresh_threshold <= 1.0:
            raise ValueError("thresholds must satisfy 0 <= stale_threshold <= fresh_threshold <= 1")


@dataclass(frozen=True)
class KnowledgeNode:
    """One architectural fact and the evidence of how current it is.

    ``base_confidence`` is the confidence at verification time (0 to 1),
    ``age_days`` the days since that verification and ``churn_commits`` the
    number of commits touching the described code since then.
    ``repo_visibility`` is ``"public repo"`` or ``"private repo"``.
    """

    id: str
    base_confidence: float
    age_days: float
    churn_commits: int
    repo_visibility: str = "public repo"

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("node id must be a non-empty string")
        object.__setattr__(self, "id", self.id.strip())
        _check_number(self.base_confidence, f"node {self.id!r} base_confidence")
        if not 0.0 <= self.base_confidence <= 1.0:
            raise ValueError(f"node {self.id!r} base_confidence must be between 0 and 1")
        _check_number(self.age_days, f"node {self.id!r} age_days")
        if isinstance(self.churn_commits, bool) or not isinstance(self.churn_commits, int):
            raise TypeError(f"node {self.id!r} churn_commits must be an integer")
        if self.churn_commits < 0:
            raise ValueError(f"node {self.id!r} churn_commits must be non-negative")
        if self.repo_visibility not in REPO_VISIBILITIES:
            raise ValueError(
                f"node {self.id!r} repo_visibility must be one of {', '.join(REPO_VISIBILITIES)}"
            )


@dataclass(frozen=True)
class NodeScore:
    """Decayed confidence for one node and the factors that produced it."""

    node_id: str
    repo_visibility: str
    base_confidence: float
    recency_factor: float
    churn_factor: float
    confidence: float
    grade: str

    def to_dict(self) -> dict[str, object]:
        return {
            "node_id": self.node_id,
            "repo_visibility": self.repo_visibility,
            "base_confidence": self.base_confidence,
            "recency_factor": self.recency_factor,
            "churn_factor": self.churn_factor,
            "confidence": self.confidence,
            "grade": self.grade,
        }


@dataclass(frozen=True)
class DecayReport:
    """Graded staleness scores for a set of knowledge nodes."""

    scores: tuple[NodeScore, ...]
    grade_counts: dict[str, int]
    mean_confidence: float

    def to_dict(self) -> dict[str, object]:
        return {
            "scores": [score.to_dict() for score in self.scores],
            "grade_counts": dict(self.grade_counts),
            "mean_confidence": self.mean_confidence,
        }

    def to_markdown(self) -> str:
        """Render the report as a Markdown table signed by the Ormas team."""
        lines = [
            "## Graded knowledge staleness",
            "",
            f"Mean confidence: {self.mean_confidence:.3f} "
            + "(" + ", ".join(f"{g}: {self.grade_counts[g]}" for g in GRADES) + ")",
            "",
            "| Node | Repo | Confidence | Grade |",
            "| --- | --- | --- | --- |",
        ]
        lines.extend(
            f"| {s.node_id} | {s.repo_visibility} | {s.confidence:.3f} | {s.grade} |"
            for s in self.scores
        )
        lines.extend(["", "The Ormas team"])
        return "\n".join(lines) + "\n"


def score_node(node: KnowledgeNode, config: DecayConfig | None = None) -> NodeScore:
    """Decay ``node``'s base confidence by its age and churn and grade it."""
    if not isinstance(node, KnowledgeNode):
        raise TypeError("node must be a KnowledgeNode")
    config = _resolve_config(config)
    recency = 0.5 ** (max(node.age_days, 0.0) / config.half_life_days)
    churn = 1.0 / (1.0 + config.churn_weight * node.churn_commits)
    confidence = node.base_confidence * recency * churn
    return NodeScore(
        node_id=node.id,
        repo_visibility=node.repo_visibility,
        base_confidence=float(node.base_confidence),
        recency_factor=recency,
        churn_factor=churn,
        confidence=confidence,
        grade=_grade(confidence, config),
    )


def score_nodes(nodes: Iterable[KnowledgeNode], config: DecayConfig | None = None) -> DecayReport:
    """Score every node and return them least-confident first.

    Negative ``age_days`` (verification timestamps slightly in the future,
    e.g. from clock skew) are treated as zero.  Raises ``TypeError`` for
    non-``KnowledgeNode`` items and ``ValueError`` for duplicate node ids.
    """
    if isinstance(nodes, (str, bytes)) or not isinstance(nodes, Iterable):
        raise TypeError("nodes must be an iterable of KnowledgeNode")
    config = _resolve_config(config)
    seen: set[str] = set()
    scores: list[NodeScore] = []
    for node in nodes:
        if not isinstance(node, KnowledgeNode):
            raise TypeError("nodes must contain only KnowledgeNode instances")
        if node.id in seen:
            raise ValueError(f"duplicate node id: {node.id!r}")
        seen.add(node.id)
        scores.append(score_node(node, config))
    scores.sort(key=lambda s: (s.confidence, s.node_id))
    counts = {grade: 0 for grade in GRADES}
    for score in scores:
        counts[score.grade] += 1
    mean = math.fsum(s.confidence for s in scores) / len(scores) if scores else 0.0
    return DecayReport(scores=tuple(scores), grade_counts=counts, mean_confidence=mean)


def _grade(confidence: float, config: DecayConfig) -> str:
    if confidence >= config.fresh_threshold:
        return "fresh"
    if confidence >= config.stale_threshold:
        return "aging"
    return "stale"


def _resolve_config(config: DecayConfig | None) -> DecayConfig:
    if config is None:
        return DecayConfig()
    if not isinstance(config, DecayConfig):
        raise TypeError("config must be a DecayConfig")
    return config


def _check_number(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
