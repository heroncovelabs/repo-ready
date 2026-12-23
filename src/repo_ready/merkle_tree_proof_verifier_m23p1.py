"""Binary SHA-256 Merkle trees over ordered byte leaves with inclusion proofs.

Hashing follows the RFC 6962 / RFC 9162 conventions so that leaf and interior
hashes can never be confused with one another:

- leaf hash: ``SHA-256(0x00 || leaf)``;
- node hash: ``SHA-256(0x01 || left || right)``.

When a level has an odd number of nodes, the last node is promoted unchanged
to the next level instead of being duplicated, which avoids the classic
"duplicate last leaf" second-preimage ambiguity.  The tree shape therefore
depends only on the number of leaves, so a proof needs to carry just the
sibling hashes; the side of each sibling is derived from the leaf index and
leaf count.

``build_tree`` and ``generate_proof`` are pure functions of their inputs, so
the same leaves always produce the same root and proofs.  Malformed inputs
(wrong types, empty leaf lists, out-of-range indices, digests of the wrong
size) raise ``TypeError`` or ``MerkleTreeError``.  ``verify_proof`` returns
``False`` for a well-formed proof that does not match the given root.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

DIGEST_SIZE = 32

_LEAF_PREFIX = b"\x00"
_NODE_PREFIX = b"\x01"


class MerkleTreeError(ValueError):
    """Raised when a tree, proof, or verification input is invalid."""


def _require_bytes(value: object, name: str) -> bytes:
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise TypeError(f"{name} must be bytes-like, got {type(value).__name__}")
    return bytes(value)


def _require_digest(value: object, name: str) -> bytes:
    digest = _require_bytes(value, name)
    if len(digest) != DIGEST_SIZE:
        raise MerkleTreeError(f"{name} must be {DIGEST_SIZE} bytes, got {len(digest)}")
    return digest


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def hash_leaf(data: bytes) -> bytes:
    """Return the domain-separated SHA-256 hash of one leaf."""
    return hashlib.sha256(_LEAF_PREFIX + _require_bytes(data, "leaf")).digest()


def hash_node(left: bytes, right: bytes) -> bytes:
    """Return the domain-separated SHA-256 hash of two child digests."""
    left = _require_digest(left, "left")
    right = _require_digest(right, "right")
    return hashlib.sha256(_NODE_PREFIX + left + right).digest()


@dataclass(frozen=True)
class MerkleTree:
    """Every level of a Merkle tree, from leaf hashes (``levels[0]``) to the root."""

    levels: tuple[tuple[bytes, ...], ...]

    @property
    def root(self) -> bytes:
        return self.levels[-1][0]

    @property
    def leaf_count(self) -> int:
        return len(self.levels[0])


@dataclass(frozen=True)
class InclusionProof:
    """Sibling hashes on the path from leaf ``leaf_index`` up to the root.

    ``siblings`` is ordered bottom-up; levels where the path node was promoted
    without a sibling contribute no entry.
    """

    leaf_index: int
    leaf_count: int
    siblings: tuple[bytes, ...]

    def __post_init__(self) -> None:
        index = _require_int(self.leaf_index, "leaf_index")
        count = _require_int(self.leaf_count, "leaf_count")
        if count < 1:
            raise MerkleTreeError(f"leaf_count must be positive, got {count}")
        if not 0 <= index < count:
            raise MerkleTreeError(f"leaf_index {index} out of range for {count} leaves")
        if not isinstance(self.siblings, tuple):
            raise TypeError("siblings must be a tuple of digests")
        for position, sibling in enumerate(self.siblings):
            _require_digest(sibling, f"siblings[{position}]")


def build_tree(leaves: Sequence[bytes]) -> MerkleTree:
    """Build the Merkle tree over ``leaves`` in the given order."""
    if isinstance(leaves, (bytes, bytearray, memoryview, str)):
        raise TypeError("leaves must be a sequence of bytes, not a single value")
    if not isinstance(leaves, Sequence):
        raise TypeError(f"leaves must be a sequence, got {type(leaves).__name__}")
    if not leaves:
        raise MerkleTreeError("cannot build a Merkle tree with no leaves")

    level = tuple(hash_leaf(leaf) for leaf in leaves)
    levels = [level]
    while len(level) > 1:
        parents = [hash_node(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            parents.append(level[-1])
        level = tuple(parents)
        levels.append(level)
    return MerkleTree(levels=tuple(levels))


def merkle_root(leaves: Sequence[bytes]) -> bytes:
    """Return the root digest of the Merkle tree over ``leaves``."""
    return build_tree(leaves).root


def generate_proof(tree: MerkleTree, leaf_index: int) -> InclusionProof:
    """Return the inclusion proof for leaf ``leaf_index`` of ``tree``."""
    if not isinstance(tree, MerkleTree):
        raise TypeError(f"tree must be a MerkleTree, got {type(tree).__name__}")
    index = _require_int(leaf_index, "leaf_index")
    if not 0 <= index < tree.leaf_count:
        raise MerkleTreeError(
            f"leaf_index {index} out of range for {tree.leaf_count} leaves"
        )

    siblings = []
    position = index
    for level in tree.levels[:-1]:
        sibling = position ^ 1
        if sibling < len(level):
            siblings.append(level[sibling])
        position //= 2
    return InclusionProof(leaf_index=index, leaf_count=tree.leaf_count, siblings=tuple(siblings))


def verify_proof(leaf: bytes, proof: InclusionProof, root: bytes) -> bool:
    """Return whether ``proof`` shows ``leaf`` is included under ``root``.

    The proof must contain exactly the number of siblings implied by its
    ``leaf_index`` and ``leaf_count``; any surplus or shortfall fails.
    """
    if not isinstance(proof, InclusionProof):
        raise TypeError(f"proof must be an InclusionProof, got {type(proof).__name__}")
    expected_root = _require_digest(root, "root")
    current = hash_leaf(leaf)

    siblings = iter(proof.siblings)
    position, width = proof.leaf_index, proof.leaf_count
    while width > 1:
        if position % 2 or position + 1 < width:
            sibling = next(siblings, None)
            if sibling is None:
                return False
            if position % 2:
                current = hash_node(sibling, current)
            else:
                current = hash_node(current, sibling)
        position //= 2
        width = (width + 1) // 2
    if next(siblings, None) is not None:
        return False
    return current == expected_root
