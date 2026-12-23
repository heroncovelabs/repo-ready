"""Binary SHA-256 Merkle trees over ordered byte leaves with inclusion proofs.

Hashing uses domain separation so that an interior node can never be confused
with a leaf (RFC 6962 style):

* ``leaf_hash(x) = SHA256(b"\\x00" + x)``
* ``node_hash(l, r) = SHA256(b"\\x01" + l + r)``

Levels are built bottom-up.  Within a level, nodes are paired left to right;
an unpaired last node is promoted to the next level unchanged (it is *not*
duplicated), so no two different leaf sequences share a root through
duplication.  An empty leaf sequence has no root and is rejected.

An inclusion proof is the list of sibling hashes, ordered from the leaf level
upwards, for every level where the node has a sibling.  Verification needs the
leaf index and the leaf count so that the tree shape, and therefore the
direction of every hash, is fully determined.

Only the Python standard library is used; all output is deterministic.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Sequence

__all__ = [
    "DIGEST_SIZE",
    "LEAF_PREFIX",
    "NODE_PREFIX",
    "MerkleTree",
    "leaf_hash",
    "merkle_root",
    "node_hash",
    "verify_proof",
]

DIGEST_SIZE = 32
LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"


def leaf_hash(data: bytes) -> bytes:
    """Return the domain-separated SHA-256 hash of a single leaf."""
    _check_bytes(data, "leaf")
    return hashlib.sha256(LEAF_PREFIX + data).digest()


def node_hash(left: bytes, right: bytes) -> bytes:
    """Return the domain-separated SHA-256 hash of two ordered child hashes."""
    _check_bytes(left, "left")
    _check_bytes(right, "right")
    return hashlib.sha256(NODE_PREFIX + left + right).digest()


def merkle_root(leaves: Sequence[bytes]) -> bytes:
    """Return the Merkle root of ``leaves``.

    Raises:
        TypeError: if ``leaves`` is not a sequence of bytes.
        ValueError: if ``leaves`` is empty.
    """
    return MerkleTree(leaves).root


class MerkleTree:
    """Immutable Merkle tree over an ordered sequence of byte leaves."""

    def __init__(self, leaves: Sequence[bytes]) -> None:
        if isinstance(leaves, (str, bytes, bytearray, memoryview)):
            raise TypeError("leaves must be a sequence of bytes, not a single value")
        items = list(leaves)
        if not items:
            raise ValueError("a Merkle tree requires at least one leaf")
        for item in items:
            _check_bytes(item, "leaf")
        level = [leaf_hash(item) for item in items]
        self._levels: list[list[bytes]] = [level]
        while len(level) > 1:
            level = _next_level(level)
            self._levels.append(level)

    @property
    def leaf_count(self) -> int:
        """Number of leaves in the tree."""
        return len(self._levels[0])

    @property
    def root(self) -> bytes:
        """The 32-byte root hash."""
        return self._levels[-1][0]

    def proof(self, index: int) -> list[bytes]:
        """Return the inclusion proof for the leaf at ``index``.

        Raises:
            TypeError: if ``index`` is not an ``int`` (bools are rejected).
            IndexError: if ``index`` is outside ``range(leaf_count)``.
        """
        _check_index(index, self.leaf_count)
        siblings: list[bytes] = []
        position = index
        for level in self._levels[:-1]:
            sibling = _sibling_index(position, len(level))
            if sibling is not None:
                siblings.append(level[sibling])
            position //= 2
        return siblings


def verify_proof(
    root: bytes,
    leaf: bytes,
    index: int,
    leaf_count: int,
    proof: Sequence[bytes],
) -> bool:
    """Return ``True`` if ``leaf`` at ``index`` is included under ``root``.

    A structurally wrong proof (wrong number of siblings, wrong sibling size,
    or a mismatched root) yields ``False``; only invalid argument types or
    out-of-range ``index``/``leaf_count`` raise.

    Raises:
        TypeError: for wrong argument types.
        ValueError: if ``leaf_count`` is less than 1 or ``root`` is not 32 bytes.
        IndexError: if ``index`` is outside ``range(leaf_count)``.
    """
    _check_bytes(root, "root")
    _check_bytes(leaf, "leaf")
    if isinstance(leaf_count, bool) or not isinstance(leaf_count, int):
        raise TypeError("leaf_count must be an int")
    if leaf_count < 1:
        raise ValueError("leaf_count must be at least 1")
    if len(root) != DIGEST_SIZE:
        raise ValueError(f"root must be {DIGEST_SIZE} bytes")
    _check_index(index, leaf_count)
    if isinstance(proof, (str, bytes, bytearray, memoryview)):
        raise TypeError("proof must be a sequence of bytes")
    siblings = list(proof)
    for sibling in siblings:
        _check_bytes(sibling, "proof element")

    current = leaf_hash(leaf)
    position = index
    size = leaf_count
    used = 0
    while size > 1:
        sibling_pos = _sibling_index(position, size)
        if sibling_pos is not None:
            if used >= len(siblings):
                return False
            sibling = siblings[used]
            used += 1
            if len(sibling) != DIGEST_SIZE:
                return False
            if position % 2 == 1:
                current = node_hash(sibling, current)
            else:
                current = node_hash(current, sibling)
        position //= 2
        size = (size + 1) // 2
    if used != len(siblings):
        return False
    return hmac.compare_digest(current, root)


def _next_level(level: list[bytes]) -> list[bytes]:
    """Pair adjacent nodes; an unpaired trailing node is promoted unchanged."""
    nxt = [node_hash(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
    if len(level) % 2 == 1:
        nxt.append(level[-1])
    return nxt


def _sibling_index(position: int, size: int) -> int | None:
    """Return the sibling of ``position`` in a level of ``size`` nodes, if any."""
    if position % 2 == 1:
        return position - 1
    if position + 1 < size:
        return position + 1
    return None


def _check_bytes(value: object, name: str) -> None:
    if not isinstance(value, bytes):
        raise TypeError(f"{name} must be bytes, not {type(value).__name__}")


def _check_index(index: object, count: int) -> None:
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError("index must be an int")
    if not 0 <= index < count:
        raise IndexError(f"index {index} out of range for {count} leaves")
