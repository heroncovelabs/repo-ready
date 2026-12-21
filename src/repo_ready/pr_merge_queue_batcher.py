"""Conflict-free merge-queue batcher for green deliveries.

A :class:`Delivery` is a pull request waiting in the merge queue of one public
repo or private repo, together with the files it touches (its footprint) and
its latest check status.  :func:`plan_batches` groups the ``"green"``
deliveries into atomic integration test batches: every batch belongs to a
single repo, holds at most ``max_batch_size`` deliveries and contains only
deliveries whose footprints are pairwise disjoint, so the batch can be tested
and merged (or rejected) as one unit without merge conflicts.  Deliveries that
are not green are held back and reported with a reason.

Footprint entries cover their whole subtree, so ``src/pkg`` conflicts with
``src/pkg/mod.py``; overlap is decided by
:func:`repo_ready.disjoint_path_guard.paths_overlap`.

Batching is first-fit in queue order (``queue_position``, then
``delivery_id``), so the plan is deterministic and independent of the order
in which deliveries are passed in.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .disjoint_path_guard import PathGuardError, normalize_path, paths_overlap

STATUSES = ("green", "red", "pending")
VISIBILITIES = ("public", "private")
DEFAULT_MAX_BATCH_SIZE = 4
SIGNATURE = "The Ormas team"


class MergeQueueError(ValueError):
    """Raised for malformed deliveries or batching options."""


@dataclass(frozen=True)
class Delivery:
    """A pull request in the merge queue and the files it touches.

    ``files`` is normalized to sorted, de-duplicated repository-relative POSIX
    paths at construction time; invalid values raise :class:`MergeQueueError`.
    """

    delivery_id: str
    repo: str
    visibility: str
    files: tuple[str, ...]
    status: str = "green"
    queue_position: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.delivery_id, str) or not self.delivery_id.strip():
            raise MergeQueueError("delivery_id must be a non-empty string")
        label = f"delivery {self.delivery_id!r}"
        if not isinstance(self.repo, str) or not self.repo.strip():
            raise MergeQueueError(f"{label}: repo must be a non-empty string")
        if self.visibility not in VISIBILITIES:
            raise MergeQueueError(
                f"{label}: visibility must be one of {VISIBILITIES}, "
                f"got {self.visibility!r}"
            )
        if self.status not in STATUSES:
            raise MergeQueueError(
                f"{label}: status must be one of {STATUSES}, got {self.status!r}"
            )
        if (
            isinstance(self.queue_position, bool)
            or not isinstance(self.queue_position, int)
            or self.queue_position < 0
        ):
            raise MergeQueueError(
                f"{label}: queue_position must be a non-negative integer"
            )
        object.__setattr__(self, "files", _normalize_files(label, self.files))

    @property
    def is_green(self) -> bool:
        return self.status == "green"


@dataclass(frozen=True)
class MergeBatch:
    """Deliveries of one repo with pairwise disjoint footprints."""

    batch_id: str
    repo: str
    visibility: str
    deliveries: tuple[Delivery, ...]

    @property
    def delivery_ids(self) -> tuple[str, ...]:
        return tuple(delivery.delivery_id for delivery in self.deliveries)

    @property
    def footprint(self) -> tuple[str, ...]:
        return tuple(sorted(path for d in self.deliveries for path in d.files))


@dataclass(frozen=True)
class HeldDelivery:
    """A delivery kept out of every batch and the reason why."""

    delivery_id: str
    reason: str


@dataclass(frozen=True)
class BatchPlan:
    """Atomic batches in test order plus the deliveries held back."""

    batches: tuple[MergeBatch, ...]
    held: tuple[HeldDelivery, ...]


def plan_batches(
    deliveries: Iterable[Delivery], *, max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
) -> BatchPlan:
    """Group green deliveries into conflict-free atomic batches.

    Each green delivery, in queue order, joins the first earlier batch of the
    same repo that has room and no footprint overlap; otherwise it opens a new
    batch.  Raises :class:`MergeQueueError` for an invalid ``max_batch_size``,
    non-:class:`Delivery` items, duplicate ids, or a repo listed as both a
    public repo and a private repo.
    """
    if (
        isinstance(max_batch_size, bool)
        or not isinstance(max_batch_size, int)
        or max_batch_size < 1
    ):
        raise MergeQueueError("max_batch_size must be a positive integer")
    ordered = _validated_queue(deliveries)

    open_batches: list[tuple[str, list[Delivery]]] = []
    held: list[HeldDelivery] = []
    for delivery in ordered:
        if not delivery.is_green:
            held.append(
                HeldDelivery(delivery.delivery_id, f"status is {delivery.status}")
            )
            continue
        for repo, members in open_batches:
            if (
                repo == delivery.repo
                and len(members) < max_batch_size
                and not any(_conflicts(delivery, member) for member in members)
            ):
                members.append(delivery)
                break
        else:
            open_batches.append((delivery.repo, [delivery]))

    batches = tuple(
        MergeBatch(
            batch_id=f"batch-{index:03d}",
            repo=repo,
            visibility=members[0].visibility,
            deliveries=tuple(members),
        )
        for index, (repo, members) in enumerate(open_batches, start=1)
    )
    return BatchPlan(batches=batches, held=tuple(held))


def render_plan(plan: BatchPlan) -> str:
    """Return a Markdown summary of ``plan`` suitable for a queue comment."""
    lines = [
        "# Graded merge-queue plan",
        "",
        f"{len(plan.batches)} atomic batch(es), {len(plan.held)} held delivery(ies).",
        "",
    ]
    for batch in plan.batches:
        lines.append(f"## {batch.batch_id} ({batch.visibility} repo {batch.repo})")
        lines.extend(
            f"- {delivery.delivery_id}: {', '.join(delivery.files)}"
            for delivery in batch.deliveries
        )
        lines.append("")
    if plan.held:
        lines.append("## Held")
        lines.extend(f"- {held.delivery_id}: {held.reason}" for held in plan.held)
        lines.append("")
    lines.extend([SIGNATURE, ""])
    return "\n".join(lines)


def _normalize_files(label: str, files: object) -> tuple[str, ...]:
    if isinstance(files, str):
        raise MergeQueueError(f"{label}: files must be a sequence of paths")
    try:
        raw = tuple(files)  # type: ignore[call-overload]
    except TypeError:
        raise MergeQueueError(f"{label}: files must be a sequence of paths") from None
    if not raw:
        raise MergeQueueError(f"{label}: files must name at least one file")
    try:
        return tuple(sorted({normalize_path(path) for path in raw}))
    except PathGuardError as error:
        raise MergeQueueError(f"{label}: {error}") from None


def _validated_queue(deliveries: Iterable[Delivery]) -> list[Delivery]:
    seen_ids: set[str] = set()
    visibility_by_repo: dict[str, str] = {}
    queue: list[Delivery] = []
    for delivery in deliveries:
        if not isinstance(delivery, Delivery):
            raise MergeQueueError(
                f"expected Delivery, got {type(delivery).__name__}"
            )
        if delivery.delivery_id in seen_ids:
            raise MergeQueueError(f"duplicate delivery id: {delivery.delivery_id!r}")
        seen_ids.add(delivery.delivery_id)
        known = visibility_by_repo.setdefault(delivery.repo, delivery.visibility)
        if known != delivery.visibility:
            raise MergeQueueError(
                f"repo {delivery.repo!r} is listed as both public repo and private repo"
            )
        queue.append(delivery)
    return sorted(queue, key=lambda d: (d.queue_position, d.delivery_id))


def _conflicts(a: Delivery, b: Delivery) -> bool:
    return any(paths_overlap(x, y) for x in a.files for y in b.files)
