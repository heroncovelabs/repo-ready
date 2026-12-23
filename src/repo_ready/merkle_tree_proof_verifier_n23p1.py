"""Binary SHA-256 Merkle trees over ordered byte leaves with inclusion proofs.

Hashing uses domain separation so a leaf can never be confused with an inner
node: a leaf digest is ``sha256(b"\\x00" + data)`` and an inner node digest is
``sha256(b"\\x01" + left + right)``.

Tree shape: leaves are paired left to right on each level.  An unpaired last
node is promoted to the next level unchanged (it is not duplicated), so the
tree is well defined for any number of leaves ``>= 1``.

Inclusion proofs are lists of :class:`ProofStep` ordered from the leaf up to
the root.  Each step carries the sibling digest and whether that sibling sits
to the left of the running hash.  Levels where the node was promoted produce
no step.

Only the Python standard library is used; all output is deterministic.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "DIGEST_SIZE",
    "ProofStep",
    "generate_proof",
    "hash_leaf",
    "hash_node",
    "merkle_root",
    "verify_proof",
]

DIGEST_SIZE = 32
LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"


@dataclass(frozen=True)
class ProofStep:
    """One level of an inclusion proof.

    ``sibling`` is the 32-byte digest next to the running hash and
    ``sibling_is_left`` says whether it is the left operand of the node hash.
    """

    sibling: bytes
    sibling_is_left: bool


def _check_bytes(value: object, name: str) -> None:
    if not isinstance(value, bytes):
        raise TypeError(f"{name} must be bytes, not {type(value).__name__}")


def _check_digest(value: object, name: str) -> None:
    _check_bytes(value, name)
    assert isinstance(value, bytes)
    if len(value) != DIGEST_SIZE:
        raise ValueError(f"{name} must be {DIGEST_SIZE} bytes, got {len(value)}")


def _check_leaves(leaves: object) -> Sequence[bytes]:
    if isinstance(leaves, (str, bytes, bytearray)) or not isinstance(leaves, Sequence):
        raise TypeError("leaves must be a sequence of bytes")
    if len(leaves) == 0:
        raise ValueError("at least one leaf is required")
    for leaf in leaves:
        _check_bytes(leaf, "leaf")
    return leaves


def hash_leaf(data: bytes) -> bytes:
    """Return the SHA-256 leaf digest of ``data``."""
    _check_bytes(data, "leaf")
    return hashlib.sha256(LEAF_PREFIX + data).digest()


def hash_node(left: bytes, right: bytes) -> bytes:
    """Return the SHA-256 inner-node digest of two child digests."""
    _check_digest(left, "left")
    _check_digest(right, "right")
    return hashlib.sha256(NODE_PREFIX + left + right).digest()


def _build_levels(leaves: Sequence[bytes]) -> list[list[bytes]]:
    """Return every tree level, from leaf digests (first) up to the root (last)."""
    level = [hash_leaf(leaf) for leaf in leaves]
    levels = [level]
    while len(level) > 1:
        parent = [hash_node(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
        if len(level) % 2 == 1:
            parent.append(level[-1])
        levels.append(parent)
        level = parent
    return levels


def merkle_root(leaves: Sequence[bytes]) -> bytes:
    """Return the Merkle root of the ordered ``leaves`` (at least one leaf)."""
    _check_leaves(leaves)
    return _build_levels(leaves)[-1][0]


def generate_proof(leaves: Sequence[bytes], index: int) -> list[ProofStep]:
    """Return the inclusion proof for ``leaves[index]``.

    Raises :class:`TypeError` for a non-integer index (booleans included) and
    :class:`ValueError` when the index is outside ``0 <= index < len(leaves)``.
    """
    _check_leaves(leaves)
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError(f"index must be int, not {type(index).__name__}")
    if not 0 <= index < len(leaves):
        raise ValueError(f"index {index} out of range for {len(leaves)} leaves")

    steps: list[ProofStep] = []
    position = index
    for level in _build_levels(leaves)[:-1]:
        if position % 2 == 1:
            steps.append(ProofStep(level[position - 1], True))
        elif position + 1 < len(level):
            steps.append(ProofStep(level[position + 1], False))
        position //= 2
    return steps


def verify_proof(leaf: bytes, proof: Sequence[ProofStep], root: bytes) -> bool:
    """Return ``True`` when ``proof`` shows ``leaf`` is under ``root``.

    Malformed arguments raise :class:`TypeError` (wrong types) or
    :class:`ValueError` (wrong digest length). A well-formed but non-matching
    proof returns ``False``.
    """
    _check_bytes(leaf, "leaf")
    _check_digest(root, "root")
    if isinstance(proof, (str, bytes, bytearray)) or not isinstance(proof, Sequence):
        raise TypeError("proof must be a sequence of ProofStep")

    current = hash_leaf(leaf)
    for step in proof:
        if not isinstance(step, ProofStep):
            raise TypeError(f"proof step must be ProofStep, not {type(step).__name__}")
        _check_digest(step.sibling, "sibling")
        if not isinstance(step.sibling_is_left, bool):
            raise TypeError("sibling_is_left must be bool")
        if step.sibling_is_left:
            current = hash_node(step.sibling, current)
        else:
            current = hash_node(current, step.sibling)
    return hmac.compare_digest(current, root)
