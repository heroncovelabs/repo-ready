"""Bind outbound task submissions to canonical work-packet SHA-256 digests.

A work packet is the JSON object a bot bridge hands out for one task, for
example a Graded job against a public repo or a private repo.  Before a task
submission leaves the bridge it must carry the SHA-256 digest of the exact
packet it answers, so the receiver can detect any drift between the packet
that was worked on and the packet that is on record.

:func:`canonical_packet_bytes` renders a packet as canonical JSON (sorted
keys, compact separators, UTF-8, no NaN or infinity) and rejects values that
have no stable JSON form.  :func:`packet_sha256` hashes those bytes,
:func:`bind_submission` stamps the digest onto a submission, and
:func:`verify_submission` / :func:`verify_submissions` check that a submission
names exactly the digest of its packet.  All results depend only on the
inputs, never on dict insertion order.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

DIGEST_FIELD = "packet_sha256"
TASK_ID_FIELD = "task_id"
SIGNATURE = "The Ormas team"

STATUS_BOUND = "bound"
STATUS_MISSING = "missing"
STATUS_MALFORMED = "malformed"
STATUS_DRIFT = "drift"
STATUS_TASK_MISMATCH = "task_mismatch"

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")


class PacketShaBinderError(ValueError):
    """Raised for packets or submissions that cannot be bound."""


class PacketDigestDriftError(PacketShaBinderError):
    """Raised when a submission already names a different packet digest."""

    def __init__(self, expected: str, actual: str) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"submission digest {actual} does not match packet digest {expected}"
        )


@dataclass(frozen=True)
class BindingVerdict:
    """Outcome of checking one submission against its work packet.

    ``status`` is one of ``bound``, ``missing``, ``malformed``, ``drift`` or
    ``task_mismatch``; only ``bound`` means the submission is safe to send.
    """

    task_id: str
    status: str
    expected: str
    actual: str | None
    message: str

    @property
    def ok(self) -> bool:
        return self.status == STATUS_BOUND

    def to_dict(self) -> dict[str, object]:
        return {
            "actual": self.actual,
            "expected": self.expected,
            "message": self.message,
            "ok": self.ok,
            "status": self.status,
            "task_id": self.task_id,
        }


@dataclass(frozen=True)
class BindingReport:
    """Verdicts for a batch of submissions, ordered by ``task_id``."""

    verdicts: tuple[BindingVerdict, ...]

    @property
    def ok(self) -> bool:
        return all(verdict.ok for verdict in self.verdicts)

    @property
    def failures(self) -> tuple[BindingVerdict, ...]:
        return tuple(verdict for verdict in self.verdicts if not verdict.ok)

    def to_dict(self) -> dict[str, object]:
        return {
            "failure_count": len(self.failures),
            "ok": self.ok,
            "total": len(self.verdicts),
            "verdicts": [verdict.to_dict() for verdict in self.verdicts],
        }

    def render_markdown(self) -> str:
        """Return a deterministic Markdown summary signed by the Ormas team."""
        lines = [
            "## Work-packet digest binding",
            "",
            f"{len(self.verdicts) - len(self.failures)} of {len(self.verdicts)} "
            "submission(s) bound to their exact work-packet digest.",
            "",
            "| Task | Status | Detail |",
            "| --- | --- | --- |",
        ]
        lines.extend(
            f"| `{verdict.task_id}` | {verdict.status} | {verdict.message} |"
            for verdict in self.verdicts
        )
        lines.extend(["", f"— {SIGNATURE}", ""])
        return "\n".join(lines)


def canonical_packet_bytes(packet: Mapping[str, Any]) -> bytes:
    """Return the canonical UTF-8 JSON encoding of ``packet``.

    Raises :class:`PacketShaBinderError` unless ``packet`` is a mapping whose
    nested values are strings, booleans, ``None``, integers, finite floats,
    lists, tuples or mappings with string keys.
    """
    if not isinstance(packet, Mapping):
        raise PacketShaBinderError(
            f"work packet must be a mapping, got {type(packet).__name__}"
        )
    _check_json_value(packet, "packet")
    text = json.dumps(
        packet,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def packet_sha256(packet: Mapping[str, Any]) -> str:
    """Return the lowercase hex SHA-256 digest of the canonical ``packet``."""
    return hashlib.sha256(canonical_packet_bytes(packet)).hexdigest()


def is_valid_digest(value: object) -> bool:
    """Return whether ``value`` is a 64-character lowercase hex digest."""
    return isinstance(value, str) and _DIGEST_RE.fullmatch(value) is not None


def bind_submission(
    submission: Mapping[str, Any], packet: Mapping[str, Any]
) -> dict[str, Any]:
    """Return a copy of ``submission`` carrying the digest of ``packet``.

    A digest already present on the submission is accepted only if it equals
    the packet digest exactly; a different valid digest raises
    :class:`PacketDigestDriftError` and anything else raises
    :class:`PacketShaBinderError`.  A ``task_id`` on the submission must match
    the packet's ``task_id`` when both are present.
    """
    if not isinstance(submission, Mapping):
        raise PacketShaBinderError(
            f"submission must be a mapping, got {type(submission).__name__}"
        )
    expected = packet_sha256(packet)
    mismatch = _task_mismatch(submission, packet)
    if mismatch is not None:
        raise PacketShaBinderError(mismatch)
    if DIGEST_FIELD in submission:
        actual = submission[DIGEST_FIELD]
        if not is_valid_digest(actual):
            raise PacketShaBinderError(
                f"{DIGEST_FIELD} must be a 64-character lowercase hex string"
            )
        if actual != expected:
            raise PacketDigestDriftError(expected, actual)
    bound = dict(submission)
    bound[DIGEST_FIELD] = expected
    return bound


def verify_submission(
    submission: Mapping[str, Any], packet: Mapping[str, Any]
) -> BindingVerdict:
    """Check that ``submission`` names exactly the digest of ``packet``.

    Malformed packets raise :class:`PacketShaBinderError`; problems with the
    submission itself are reported in the returned :class:`BindingVerdict`.
    """
    expected = packet_sha256(packet)
    task_id = _task_id(packet, submission)
    if not isinstance(submission, Mapping):
        return BindingVerdict(
            task_id,
            STATUS_MALFORMED,
            expected,
            None,
            f"submission must be a mapping, got {type(submission).__name__}",
        )
    mismatch = _task_mismatch(submission, packet)
    if mismatch is not None:
        return BindingVerdict(task_id, STATUS_TASK_MISMATCH, expected, None, mismatch)
    if DIGEST_FIELD not in submission:
        return BindingVerdict(
            task_id, STATUS_MISSING, expected, None, f"{DIGEST_FIELD} is missing"
        )
    actual = submission[DIGEST_FIELD]
    if not is_valid_digest(actual):
        return BindingVerdict(
            task_id,
            STATUS_MALFORMED,
            expected,
            actual if isinstance(actual, str) else None,
            f"{DIGEST_FIELD} must be a 64-character lowercase hex string",
        )
    if actual != expected:
        return BindingVerdict(
            task_id,
            STATUS_DRIFT,
            expected,
            actual,
            "digest drifted from the canonical work packet",
        )
    return BindingVerdict(
        task_id, STATUS_BOUND, expected, actual, "digest matches the work packet"
    )


def verify_submissions(
    pairs: Iterable[tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> BindingReport:
    """Verify ``(submission, packet)`` pairs and return a sorted report.

    Every packet must carry a non-empty string ``task_id`` and task ids must be
    unique; otherwise :class:`PacketShaBinderError` is raised.
    """
    verdicts: dict[str, BindingVerdict] = {}
    for pair in pairs:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise PacketShaBinderError("each item must be a (submission, packet) pair")
        submission, packet = pair
        packet_task_id = packet.get(TASK_ID_FIELD) if isinstance(packet, Mapping) else None
        if not isinstance(packet_task_id, str) or not packet_task_id.strip():
            raise PacketShaBinderError("each work packet needs a non-empty task_id")
        if packet_task_id in verdicts:
            raise PacketShaBinderError(f"duplicate task id: {packet_task_id!r}")
        verdicts[packet_task_id] = verify_submission(submission, packet)
    return BindingReport(tuple(verdicts[key] for key in sorted(verdicts)))


def _check_json_value(value: object, where: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PacketShaBinderError(f"{where}: non-finite number is not allowed")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise PacketShaBinderError(
                    f"{where}: keys must be strings, got {type(key).__name__}"
                )
            _check_json_value(item, f"{where}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _check_json_value(item, f"{where}[{index}]")
        return
    raise PacketShaBinderError(
        f"{where}: unsupported value type {type(value).__name__}"
    )


def _task_id(packet: Mapping[str, Any], submission: object) -> str:
    for source in (packet, submission):
        if isinstance(source, Mapping):
            value = source.get(TASK_ID_FIELD)
            if isinstance(value, str) and value:
                return value
    return ""


def _task_mismatch(
    submission: Mapping[str, Any], packet: Mapping[str, Any]
) -> str | None:
    if TASK_ID_FIELD not in submission or TASK_ID_FIELD not in packet:
        return None
    if submission[TASK_ID_FIELD] == packet[TASK_ID_FIELD]:
        return None
    return (
        f"submission task_id {submission[TASK_ID_FIELD]!r} does not match "
        f"packet task_id {packet[TASK_ID_FIELD]!r}"
    )
