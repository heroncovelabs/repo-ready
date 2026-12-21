"""Plan cleanup of expired temporary build artifacts.

:func:`plan_artifact_retention` is a pure, offline, standard-library planner.
It takes the build artifacts stored for a public repo or a private repo, the
current time and a :class:`RetentionPolicy`, and returns a
:class:`RetentionPlan` with one :class:`RetentionDecision` per artifact.

Rules, applied in order to each artifact:

1. a ``pinned`` artifact is always retained (reason ``"pinned"``);
2. a release artifact is retained when it is one of the
   ``keep_latest_releases`` newest releases of its repo (reason
   ``"latest-release"``); every other release is retained as well (reason
   ``"release"``), because only temporary artifacts are cleaned up;
3. a temporary artifact whose age is greater than ``temporary_ttl_seconds``
   is selected for deletion (reason ``"expired"``);
4. any other temporary artifact is retained (reason ``"fresh"``).

"Newest" orders releases by ``created_at`` and breaks ties by ``name``, so
the plan depends only on the inputs, never on their order.  Decisions are
sorted by ``(repo, name)``.  Invalid input raises
:class:`ArtifactRetentionError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

KIND_TEMPORARY = "temporary"
KIND_RELEASE = "release"
KINDS = (KIND_TEMPORARY, KIND_RELEASE)

VISIBILITY_PUBLIC = "public repo"
VISIBILITY_PRIVATE = "private repo"
VISIBILITIES = (VISIBILITY_PUBLIC, VISIBILITY_PRIVATE)

REASON_PINNED = "pinned"
REASON_LATEST_RELEASE = "latest-release"
REASON_RELEASE = "release"
REASON_EXPIRED = "expired"
REASON_FRESH = "fresh"

SIGNATURE = "The Ormas team"


class ArtifactRetentionError(ValueError):
    """Raised for malformed artifacts, policies or planning inputs."""


def _require_non_negative_int(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ArtifactRetentionError(f"{label} must be a non-negative integer")


def _require_text(value: object, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ArtifactRetentionError(f"{label} must be a non-empty string")


@dataclass(frozen=True)
class BuildArtifact:
    """One stored build artifact.

    ``created_at`` is a Unix timestamp in whole seconds.  ``visibility`` is
    ``"public repo"`` or ``"private repo"``.
    """

    name: str
    repo: str
    kind: str
    created_at: int
    pinned: bool = False
    visibility: str = VISIBILITY_PUBLIC

    def __post_init__(self) -> None:
        _require_text(self.name, "artifact name")
        _require_text(self.repo, f"artifact {self.name!r}: repo")
        if self.kind not in KINDS:
            raise ArtifactRetentionError(
                f"artifact {self.name!r}: kind must be one of {KINDS}, got {self.kind!r}"
            )
        _require_non_negative_int(self.created_at, f"artifact {self.name!r}: created_at")
        if not isinstance(self.pinned, bool):
            raise ArtifactRetentionError(f"artifact {self.name!r}: pinned must be a bool")
        if self.visibility not in VISIBILITIES:
            raise ArtifactRetentionError(
                f"artifact {self.name!r}: visibility must be one of {VISIBILITIES},"
                f" got {self.visibility!r}"
            )


@dataclass(frozen=True)
class RetentionPolicy:
    """How long temporary artifacts live and how many releases stay latest."""

    temporary_ttl_seconds: int
    keep_latest_releases: int = 1

    def __post_init__(self) -> None:
        _require_non_negative_int(self.temporary_ttl_seconds, "temporary_ttl_seconds")
        _require_non_negative_int(self.keep_latest_releases, "keep_latest_releases")
        if self.keep_latest_releases < 1:
            raise ArtifactRetentionError("keep_latest_releases must be at least 1")


@dataclass(frozen=True)
class RetentionDecision:
    """The planned outcome for one artifact."""

    artifact: BuildArtifact
    delete: bool
    reason: str
    age_seconds: int

    def to_dict(self) -> dict[str, object]:
        return {
            "age_seconds": self.age_seconds,
            "created_at": self.artifact.created_at,
            "delete": self.delete,
            "kind": self.artifact.kind,
            "name": self.artifact.name,
            "pinned": self.artifact.pinned,
            "reason": self.reason,
            "repo": self.artifact.repo,
            "visibility": self.artifact.visibility,
        }


@dataclass(frozen=True)
class RetentionPlan:
    """All decisions of one planning run, sorted by ``(repo, name)``."""

    now: int
    decisions: tuple[RetentionDecision, ...]

    @property
    def to_delete(self) -> tuple[BuildArtifact, ...]:
        return tuple(d.artifact for d in self.decisions if d.delete)

    @property
    def to_retain(self) -> tuple[BuildArtifact, ...]:
        return tuple(d.artifact for d in self.decisions if not d.delete)

    @property
    def reclaimed_names(self) -> tuple[str, ...]:
        return tuple(artifact.name for artifact in self.to_delete)

    def to_dict(self) -> dict[str, object]:
        return {
            "decisions": [decision.to_dict() for decision in self.decisions],
            "delete_count": len(self.to_delete),
            "now": self.now,
            "retain_count": len(self.to_retain),
        }

    def render_text(self) -> str:
        """Human-readable summary, signed for external sharing."""
        lines = [
            f"Artifact retention plan: {len(self.to_delete)} to delete,"
            f" {len(self.to_retain)} to retain."
        ]
        for visibility in VISIBILITIES:
            scoped = [d for d in self.decisions if d.artifact.visibility == visibility]
            if not scoped:
                continue
            deleted = sum(1 for d in scoped if d.delete)
            lines.append(f"{visibility}: {deleted} of {len(scoped)} selected for cleanup")
        for decision in self.decisions:
            action = "DELETE" if decision.delete else "KEEP"
            lines.append(
                f"  {action} {decision.artifact.repo}/{decision.artifact.name}"
                f" ({decision.reason}, age {decision.age_seconds}s)"
            )
        lines.append(f"-- {SIGNATURE}")
        return "\n".join(lines)


def plan_artifact_retention(
    artifacts: Iterable[BuildArtifact], now: int, policy: RetentionPolicy
) -> RetentionPlan:
    """Decide which artifacts to delete and which to retain at time ``now``."""
    _require_non_negative_int(now, "now")
    if not isinstance(policy, RetentionPolicy):
        raise ArtifactRetentionError("policy must be a RetentionPolicy")
    if isinstance(artifacts, (str, bytes)):
        raise ArtifactRetentionError("artifacts must be an iterable of BuildArtifact")
    try:
        items = tuple(artifacts)
    except TypeError:
        raise ArtifactRetentionError(
            "artifacts must be an iterable of BuildArtifact"
        ) from None

    seen: set[tuple[str, str]] = set()
    for artifact in items:
        if not isinstance(artifact, BuildArtifact):
            raise ArtifactRetentionError("artifacts must be an iterable of BuildArtifact")
        key = (artifact.repo, artifact.name)
        if key in seen:
            raise ArtifactRetentionError(
                f"duplicate artifact {artifact.name!r} in repo {artifact.repo!r}"
            )
        seen.add(key)
        if artifact.created_at > now:
            raise ArtifactRetentionError(
                f"artifact {artifact.name!r}: created_at {artifact.created_at}"
                f" is after now {now}"
            )

    releases_by_repo: dict[str, list[BuildArtifact]] = {}
    for artifact in items:
        if artifact.kind == KIND_RELEASE:
            releases_by_repo.setdefault(artifact.repo, []).append(artifact)
    latest: set[tuple[str, str]] = set()
    for repo, releases in releases_by_repo.items():
        newest = sorted(releases, key=lambda a: (a.created_at, a.name), reverse=True)
        latest.update((repo, a.name) for a in newest[: policy.keep_latest_releases])

    decisions = []
    for artifact in sorted(items, key=lambda a: (a.repo, a.name)):
        age = now - artifact.created_at
        if artifact.pinned:
            reason = REASON_PINNED
        elif artifact.kind == KIND_RELEASE:
            in_latest = (artifact.repo, artifact.name) in latest
            reason = REASON_LATEST_RELEASE if in_latest else REASON_RELEASE
        elif age > policy.temporary_ttl_seconds:
            reason = REASON_EXPIRED
        else:
            reason = REASON_FRESH
        decisions.append(
            RetentionDecision(
                artifact=artifact,
                delete=reason == REASON_EXPIRED,
                reason=reason,
                age_seconds=age,
            )
        )
    return RetentionPlan(now=now, decisions=tuple(decisions))
