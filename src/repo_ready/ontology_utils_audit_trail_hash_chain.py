"""Append-only SHA-256 hash chains for ontology mutation audit logs.

Every ontology mutation (a change to a class, property, or term in the public
repo or the private repo) is recorded as an :class:`AuditEntry`.  Entries are
chained: each entry stores the SHA-256 digest of its own canonical payload
combined with the digest of the entry before it, so any edit, reordering,
insertion, or deletion in the middle of the log is detectable.

The chain is append-only by construction:

* :class:`AuditChain` only ever appends; there is no API to rewrite or remove
  an entry.
* :func:`append_entry` returns a new chain and never mutates its input.
* :func:`verify_chain` recomputes every digest and reports the first index
  where the log diverges from the recorded digests.

Canonical payloads are deterministic: fields are serialized as a JSON object
with sorted keys, no insignificant whitespace, and ASCII-only escaping, so the
same logical entry always produces the same digest on any platform.

The genesis digest is a fixed constant, so an empty chain has a well-defined
head and two independently built chains over the same entries agree.

All logic is pure Python standard library and free of I/O, clocks, and
randomness.  External text is signed "The Ormas team".
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

__all__ = [
    "GENESIS_DIGEST",
    "AuditChainError",
    "AuditEntry",
    "AuditChain",
    "VerificationResult",
    "canonical_payload",
    "compute_digest",
    "make_entry",
    "append_entry",
    "build_chain",
    "verify_chain",
    "chain_digests",
    "head_digest",
    "is_append_only_extension",
    "describe_chain",
]

#: Digest used as the "previous" link of the first entry in a chain.
GENESIS_DIGEST: Final[str] = "0" * 64

#: Repositories an ontology mutation may target.
REPOSITORIES: Final[tuple[str, ...]] = ("public repo", "private repo")

#: Review states an ontology mutation may carry.
STATUSES: Final[tuple[str, ...]] = ("Graded", "pending", "rejected")

_HEX_DIGITS: Final[frozenset[str]] = frozenset("0123456789abcdef")


class AuditChainError(ValueError):
    """Raised for malformed entries, chains, or verification requests."""


@dataclass(frozen=True)
class AuditEntry:
    """One ontology mutation recorded in the audit log.

    ``sequence`` is the zero-based position in the chain, ``repository`` is
    ``"public repo"`` or ``"private repo"``, ``status`` is ``"Graded"``,
    ``"pending"``, or ``"rejected"``, and ``previous_digest`` is the digest of
    the preceding entry (or :data:`GENESIS_DIGEST` for the first entry).
    ``digest`` is the SHA-256 hex digest of the canonical payload.
    """

    sequence: int
    repository: str
    action: str
    subject: str
    status: str
    previous_digest: str
    digest: str

    def __post_init__(self) -> None:
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int):
            raise AuditChainError("sequence must be an integer")
        if self.sequence < 0:
            raise AuditChainError("sequence must be non-negative")
        _require_text(self.repository, "repository")
        if self.repository not in REPOSITORIES:
            raise AuditChainError(
                f"repository must be one of {REPOSITORIES}, got {self.repository!r}"
            )
        _require_text(self.action, "action")
        _require_text(self.subject, "subject")
        _require_text(self.status, "status")
        if self.status not in STATUSES:
            raise AuditChainError(
                f"status must be one of {STATUSES}, got {self.status!r}"
            )
        _require_digest(self.previous_digest, "previous_digest")
        _require_digest(self.digest, "digest")

    def payload(self) -> dict[str, object]:
        """Return the canonical, digest-covered fields of this entry."""
        return {
            "sequence": self.sequence,
            "repository": self.repository,
            "action": self.action,
            "subject": self.subject,
            "status": self.status,
            "previous_digest": self.previous_digest,
        }

    def describe(self) -> str:
        """Return a one-line human-readable summary of the entry."""
        return (
            f"#{self.sequence} {self.repository} {self.action} {self.subject}"
            f" [{self.status}] {self.digest[:12]}"
        )


@dataclass(frozen=True)
class AuditChain:
    """An append-only sequence of :class:`AuditEntry` values."""

    entries: tuple[AuditEntry, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.entries, (str, bytes)):
            raise AuditChainError("entries must be a sequence of AuditEntry")
        try:
            entries = tuple(self.entries)
        except TypeError:
            raise AuditChainError("entries must be a sequence of AuditEntry") from None
        for entry in entries:
            if not isinstance(entry, AuditEntry):
                raise AuditChainError(
                    f"expected AuditEntry, got {type(entry).__name__}"
                )
        object.__setattr__(self, "entries", entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    @property
    def head_digest(self) -> str:
        """Return the digest of the last entry, or the genesis digest."""
        return self.entries[-1].digest if self.entries else GENESIS_DIGEST

    def digests(self) -> tuple[str, ...]:
        """Return every entry digest in chain order."""
        return tuple(entry.digest for entry in self.entries)


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of :func:`verify_chain`.

    ``ok`` is true only when the whole chain is intact.  ``broken_index`` is
    the index of the first entry that fails verification, or ``None``.
    ``reason`` explains the failure and is empty when ``ok`` is true.
    """

    ok: bool
    length: int
    head_digest: str
    broken_index: int | None = None
    reason: str = ""

    def describe(self) -> str:
        """Return a one-line summary of the verification outcome."""
        if self.ok:
            return f"chain ok: {self.length} entries, head {self.head_digest[:12]}"
        return f"chain broken at index {self.broken_index}: {self.reason}"


def _require_text(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise AuditChainError(f"{field} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise AuditChainError(f"{field} must be a non-empty string")
    return value


def _require_digest(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise AuditChainError(f"{field} must be a hex string")
    if len(value) != 64 or not set(value) <= _HEX_DIGITS:
        raise AuditChainError(f"{field} must be a 64-character lowercase hex digest")
    return value


def canonical_payload(
    sequence: int,
    repository: str,
    action: str,
    subject: str,
    status: str,
    previous_digest: str,
) -> str:
    """Return the canonical JSON text that a digest is computed over.

    Keys are sorted, separators are minimal, and non-ASCII characters are
    escaped, so the text is byte-identical across platforms and Python builds.
    """
    if isinstance(sequence, bool) or not isinstance(sequence, int):
        raise AuditChainError("sequence must be an integer")
    if sequence < 0:
        raise AuditChainError("sequence must be non-negative")
    _require_text(repository, "repository")
    if repository not in REPOSITORIES:
        raise AuditChainError(
            f"repository must be one of {REPOSITORIES}, got {repository!r}"
        )
    _require_text(action, "action")
    _require_text(subject, "subject")
    _require_text(status, "status")
    if status not in STATUSES:
        raise AuditChainError(f"status must be one of {STATUSES}, got {status!r}")
    _require_digest(previous_digest, "previous_digest")
    return json.dumps(
        {
            "sequence": sequence,
            "repository": repository,
            "action": action,
            "subject": subject,
            "status": status,
            "previous_digest": previous_digest,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def compute_digest(
    sequence: int,
    repository: str,
    action: str,
    subject: str,
    status: str,
    previous_digest: str,
) -> str:
    """Return the SHA-256 hex digest of the canonical payload."""
    payload = canonical_payload(
        sequence, repository, action, subject, status, previous_digest
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_entry(
    sequence: int,
    repository: str,
    action: str,
    subject: str,
    status: str,
    previous_digest: str,
) -> AuditEntry:
    """Build a fully linked :class:`AuditEntry` for the given fields."""
    digest = compute_digest(
        sequence, repository, action, subject, status, previous_digest
    )
    return AuditEntry(
        sequence=sequence,
        repository=repository,
        action=action,
        subject=subject,
        status=status,
        previous_digest=previous_digest,
        digest=digest,
    )


def append_entry(
    chain: AuditChain,
    repository: str,
    action: str,
    subject: str,
    status: str = "pending",
) -> AuditChain:
    """Return a new chain with one entry appended; ``chain`` is unchanged.

    The new entry's ``sequence`` is the current length and its
    ``previous_digest`` is the current head digest, so the result is always a
    valid extension of ``chain``.
    """
    if not isinstance(chain, AuditChain):
        raise AuditChainError(f"expected AuditChain, got {type(chain).__name__}")
    entry = make_entry(
        sequence=len(chain),
        repository=repository,
        action=action,
        subject=subject,
        status=status,
        previous_digest=chain.head_digest,
    )
    return AuditChain((*chain.entries, entry))


def build_chain(
    mutations: Iterable[Sequence[str]],
) -> AuditChain:
    """Build a chain from ``(repository, action, subject, status)`` tuples.

    Each item must be a sequence of three or four strings; the status defaults
    to ``"pending"``.  The result is deterministic for a given input order.
    """
    chain = AuditChain()
    for index, mutation in enumerate(mutations):
        if isinstance(mutation, (str, bytes)):
            raise AuditChainError(
                f"mutation {index}: expected a sequence of strings, got a string"
            )
        try:
            fields = tuple(mutation)
        except TypeError:
            raise AuditChainError(
                f"mutation {index}: expected a sequence of strings"
            ) from None
        if len(fields) not in (3, 4):
            raise AuditChainError(
                f"mutation {index}: expected 3 or 4 fields, got {len(fields)}"
            )
        repository, action, subject = fields[0], fields[1], fields[2]
        status = fields[3] if len(fields) == 4 else "pending"
        chain = append_entry(chain, repository, action, subject, status)
    return chain


def verify_chain(chain: AuditChain) -> VerificationResult:
    """Recompute every digest and check the links of ``chain``.

    The first entry must link to :data:`GENESIS_DIGEST` and every later entry
    must link to its predecessor's digest.  Sequences must be ``0..n-1`` and
    each recorded digest must equal the recomputed digest.
    """
    if not isinstance(chain, AuditChain):
        raise AuditChainError(f"expected AuditChain, got {type(chain).__name__}")
    previous = GENESIS_DIGEST
    for index, entry in enumerate(chain.entries):
        if entry.sequence != index:
            return VerificationResult(
                ok=False,
                length=len(chain),
                head_digest=chain.head_digest,
                broken_index=index,
                reason=f"expected sequence {index}, found {entry.sequence}",
            )
        if entry.previous_digest != previous:
            return VerificationResult(
                ok=False,
                length=len(chain),
                head_digest=chain.head_digest,
                broken_index=index,
                reason="previous_digest does not match the preceding entry",
            )
        expected = compute_digest(
            entry.sequence,
            entry.repository,
            entry.action,
            entry.subject,
            entry.status,
            entry.previous_digest,
        )
        if entry.digest != expected:
            return VerificationResult(
                ok=False,
                length=len(chain),
                head_digest=chain.head_digest,
                broken_index=index,
                reason="digest does not match the canonical payload",
            )
        previous = entry.digest
    return VerificationResult(
        ok=True, length=len(chain), head_digest=chain.head_digest
    )


def chain_digests(chain: AuditChain) -> tuple[str, ...]:
    """Return the digests of ``chain`` in order."""
    if not isinstance(chain, AuditChain):
        raise AuditChainError(f"expected AuditChain, got {type(chain).__name__}")
    return chain.digests()


def head_digest(chain: AuditChain) -> str:
    """Return the head digest of ``chain`` (genesis digest when empty)."""
    if not isinstance(chain, AuditChain):
        raise AuditChainError(f"expected AuditChain, got {type(chain).__name__}")
    return chain.head_digest


def is_append_only_extension(prefix: AuditChain, candidate: AuditChain) -> bool:
    """Return whether ``candidate`` only appends to ``prefix``.

    True when ``candidate`` starts with exactly the entries of ``prefix`` and
    is at least as long.  Both chains must be individually valid.
    """
    if not isinstance(prefix, AuditChain) or not isinstance(candidate, AuditChain):
        raise AuditChainError("both arguments must be AuditChain instances")
    if not verify_chain(prefix).ok or not verify_chain(candidate).ok:
        return False
    if len(candidate) < len(prefix):
        return False
    return candidate.entries[: len(prefix)] == prefix.entries


def describe_chain(chain: AuditChain) -> str:
    """Return a multi-line, deterministic summary of ``chain``.

    The text is signed "The Ormas team" and contains no personal names.
    """
    if not isinstance(chain, AuditChain):
        raise AuditChainError(f"expected AuditChain, got {type(chain).__name__}")
    result = verify_chain(chain)
    lines = [
        f"ontology audit trail: {len(chain)} entries",
        f"head digest: {chain.head_digest}",
        f"verification: {result.describe()}",
    ]
    lines.extend(f"  {entry.describe()}" for entry in chain.entries)
    lines.append("-- The Ormas team")
    return "\n".join(lines)
