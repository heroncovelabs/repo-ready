"""Reconcile local swarm work-queue entries against settled receipt ledgers.

A :class:`QueueEntry` is the local record of one job: its ``job_id``, the
repository visibility (``"public repo"`` or ``"private repo"``), whether the
job is Graded, and its local ``status`` (``"queued"``, ``"running"`` or
``"submitted"``).  A :class:`SettledReceipt` is one line of the settled
receipt ledger: a ``receipt_id`` recording the ``outcome`` (``"accepted"`` or
``"rejected"``) of a job.

:func:`reconcile` pairs both sides by ``job_id`` and returns a
:class:`ReconciliationReport`.  Each pair lands in exactly one bucket:

* ``matched`` - a submitted queue entry with exactly one consistent receipt;
* ``in_flight`` - a queued or running entry with no receipt yet (not a fault);
* a :class:`Finding` of one of the :data:`FINDING_KINDS`:

  - ``orphaned_receipt``: a receipt whose job is absent from the local queue;
  - ``unrecorded_job``: a submitted job with no settled receipt;
  - ``stale_queue_entry``: a receipt exists but the queue still shows the job
    as queued or running;
  - ``duplicate_receipt``: more than one receipt settles the same job;
  - ``field_mismatch``: the receipt disagrees with the queue entry on
    repository visibility or Graded status.

Malformed entries, duplicate queue ``job_id`` values and duplicate
``receipt_id`` values raise :class:`ReconcileError`.  The report depends only
on the input contents, never on their order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
VISIBILITIES = (PUBLIC_REPO, PRIVATE_REPO)

QUEUE_STATUSES = ("queued", "running", "submitted")
RECEIPT_OUTCOMES = ("accepted", "rejected")

ORPHANED_RECEIPT = "orphaned_receipt"
UNRECORDED_JOB = "unrecorded_job"
STALE_QUEUE_ENTRY = "stale_queue_entry"
DUPLICATE_RECEIPT = "duplicate_receipt"
FIELD_MISMATCH = "field_mismatch"
FINDING_KINDS = (
    ORPHANED_RECEIPT,
    UNRECORDED_JOB,
    STALE_QUEUE_ENTRY,
    DUPLICATE_RECEIPT,
    FIELD_MISMATCH,
)

SIGNATURE = "The Ormas team"


class ReconcileError(ValueError):
    """Raised for malformed queue entries, receipts or duplicate identifiers."""


def _require_text(owner: str, name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReconcileError(f"{owner}: {name} must be a non-empty string")
    return value.strip()


def _require_choice(owner: str, name: str, value: object, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ReconcileError(f"{owner}: {name} must be one of {', '.join(choices)}")
    return value


def _require_bool(owner: str, name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ReconcileError(f"{owner}: {name} must be a boolean")
    return value


def _field(owner: str, data: object, name: str) -> object:
    if not isinstance(data, Mapping):
        raise ReconcileError(f"{owner} must be a mapping")
    if name not in data:
        raise ReconcileError(f"{owner}: missing field {name!r}")
    return data[name]


@dataclass(frozen=True)
class QueueEntry:
    """One job in the local work queue."""

    job_id: str
    visibility: str
    graded: bool
    status: str

    def __post_init__(self) -> None:
        job_id = _require_text("queue entry", "job_id", self.job_id)
        owner = f"queue entry {job_id!r}"
        object.__setattr__(self, "job_id", job_id)
        _require_choice(owner, "visibility", self.visibility, VISIBILITIES)
        _require_bool(owner, "graded", self.graded)
        _require_choice(owner, "status", self.status, QUEUE_STATUSES)

    @classmethod
    def from_mapping(cls, data: object) -> QueueEntry:
        owner = "queue entry"
        return cls(
            job_id=_field(owner, data, "job_id"),  # type: ignore[arg-type]
            visibility=_field(owner, data, "visibility"),  # type: ignore[arg-type]
            graded=_field(owner, data, "graded"),  # type: ignore[arg-type]
            status=_field(owner, data, "status"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class SettledReceipt:
    """One settled entry of the receipt ledger."""

    receipt_id: str
    job_id: str
    visibility: str
    graded: bool
    outcome: str

    def __post_init__(self) -> None:
        receipt_id = _require_text("receipt", "receipt_id", self.receipt_id)
        owner = f"receipt {receipt_id!r}"
        object.__setattr__(self, "receipt_id", receipt_id)
        object.__setattr__(self, "job_id", _require_text(owner, "job_id", self.job_id))
        _require_choice(owner, "visibility", self.visibility, VISIBILITIES)
        _require_bool(owner, "graded", self.graded)
        _require_choice(owner, "outcome", self.outcome, RECEIPT_OUTCOMES)

    @classmethod
    def from_mapping(cls, data: object) -> SettledReceipt:
        owner = "receipt"
        return cls(
            receipt_id=_field(owner, data, "receipt_id"),  # type: ignore[arg-type]
            job_id=_field(owner, data, "job_id"),  # type: ignore[arg-type]
            visibility=_field(owner, data, "visibility"),  # type: ignore[arg-type]
            graded=_field(owner, data, "graded"),  # type: ignore[arg-type]
            outcome=_field(owner, data, "outcome"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class Finding:
    """One reconciliation problem for a single job."""

    kind: str
    job_id: str
    detail: str
    receipt_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "detail": self.detail,
            "job_id": self.job_id,
            "kind": self.kind,
            "receipt_ids": list(self.receipt_ids),
        }


@dataclass(frozen=True)
class ReconciliationReport:
    """Outcome of :func:`reconcile`; every tuple is sorted."""

    matched: tuple[str, ...]
    in_flight: tuple[str, ...]
    findings: tuple[Finding, ...]

    @property
    def is_clean(self) -> bool:
        return not self.findings

    def findings_of(self, kind: str) -> tuple[Finding, ...]:
        if kind not in FINDING_KINDS:
            raise ReconcileError(f"unknown finding kind {kind!r}")
        return tuple(finding for finding in self.findings if finding.kind == kind)

    def counts(self) -> dict[str, int]:
        return {kind: len(self.findings_of(kind)) for kind in FINDING_KINDS}

    def to_dict(self) -> dict[str, object]:
        return {
            "counts": self.counts(),
            "findings": [finding.to_dict() for finding in self.findings],
            "in_flight": list(self.in_flight),
            "is_clean": self.is_clean,
            "matched": list(self.matched),
        }

    def render_text(self) -> str:
        """Human-readable summary, signed by :data:`SIGNATURE`."""
        status = "clean" if self.is_clean else f"{len(self.findings)} finding(s)"
        lines = [
            f"Work registry reconciliation: {status}",
            f"Matched: {len(self.matched)}; in flight: {len(self.in_flight)}",
        ]
        lines.extend(
            f"- [{finding.kind}] {finding.job_id}: {finding.detail}"
            for finding in self.findings
        )
        lines.extend(["", f"-- {SIGNATURE}"])
        return "\n".join(lines)


def _index_queue(entries: Iterable[QueueEntry]) -> dict[str, QueueEntry]:
    queue: dict[str, QueueEntry] = {}
    for entry in entries:
        if not isinstance(entry, QueueEntry):
            raise ReconcileError("queue entries must be QueueEntry instances")
        if entry.job_id in queue:
            raise ReconcileError(f"duplicate queue job_id {entry.job_id!r}")
        queue[entry.job_id] = entry
    return queue


def _index_receipts(receipts: Iterable[SettledReceipt]) -> dict[str, list[SettledReceipt]]:
    by_job: dict[str, list[SettledReceipt]] = {}
    seen_ids: set[str] = set()
    for receipt in receipts:
        if not isinstance(receipt, SettledReceipt):
            raise ReconcileError("receipts must be SettledReceipt instances")
        if receipt.receipt_id in seen_ids:
            raise ReconcileError(f"duplicate receipt_id {receipt.receipt_id!r}")
        seen_ids.add(receipt.receipt_id)
        by_job.setdefault(receipt.job_id, []).append(receipt)
    for job_receipts in by_job.values():
        job_receipts.sort(key=lambda receipt: receipt.receipt_id)
    return by_job


def _mismatches(entry: QueueEntry, receipt: SettledReceipt) -> list[str]:
    problems = []
    if entry.visibility != receipt.visibility:
        problems.append(
            f"visibility is {entry.visibility} in queue but {receipt.visibility} in ledger"
        )
    if entry.graded != receipt.graded:
        problems.append(
            f"Graded is {entry.graded} in queue but {receipt.graded} in ledger"
        )
    return problems


def _reconcile_job(
    job_id: str, entry: QueueEntry | None, receipts: list[SettledReceipt]
) -> str | Finding:
    """Return ``"matched"``, ``"in_flight"`` or the job's :class:`Finding`."""
    receipt_ids = tuple(receipt.receipt_id for receipt in receipts)
    if entry is None:
        return Finding(
            ORPHANED_RECEIPT, job_id, "settled receipt has no local queue entry", receipt_ids
        )
    if not receipts:
        if entry.status == "submitted":
            return Finding(UNRECORDED_JOB, job_id, "submitted job has no settled receipt")
        return "in_flight"
    if len(receipts) > 1:
        return Finding(
            DUPLICATE_RECEIPT, job_id, f"{len(receipts)} receipts settle one job", receipt_ids
        )
    if entry.status != "submitted":
        return Finding(
            STALE_QUEUE_ENTRY,
            job_id,
            f"receipt is settled but queue status is {entry.status}",
            receipt_ids,
        )
    problems = _mismatches(entry, receipts[0])
    if problems:
        return Finding(FIELD_MISMATCH, job_id, "; ".join(problems), receipt_ids)
    return "matched"


def reconcile(
    queue_entries: Iterable[QueueEntry], receipts: Iterable[SettledReceipt]
) -> ReconciliationReport:
    """Reconcile the local queue against the settled receipt ledger."""
    queue = _index_queue(queue_entries)
    ledger = _index_receipts(receipts)

    matched: list[str] = []
    in_flight: list[str] = []
    findings: list[Finding] = []
    for job_id in sorted(set(queue) | set(ledger)):
        result = _reconcile_job(job_id, queue.get(job_id), ledger.get(job_id, []))
        if isinstance(result, Finding):
            findings.append(result)
        elif result == "matched":
            matched.append(job_id)
        else:
            in_flight.append(job_id)

    findings.sort(key=lambda finding: (FINDING_KINDS.index(finding.kind), finding.job_id))
    return ReconciliationReport(tuple(matched), tuple(in_flight), tuple(findings))
