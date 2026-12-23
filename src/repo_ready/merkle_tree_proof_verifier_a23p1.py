"""Binary SHA-256 Merkle trees over ordered byte leaves, with inclusion proofs.

Hashing follows RFC 6962 domain separation so a leaf can never be confused
with an interior node: a leaf hashes as ``SHA256(0x00 || data)`` and an
interior node as ``SHA256(0x01 || left || right)``.  When a level has an odd
number of nodes, the last node is promoted unchanged to the next level rather
than duplicated, which avoids the duplicate-leaf ambiguity of
Bitcoin-style trees.

:func:`build_tree` returns every level of the tree, :func:`generate_proof`
produces an :class:`InclusionProof` for one leaf, and :func:`verify_proof`
recomputes the root from a leaf and its proof.  The proof carries only the
sibling hashes; which side each sibling sits on is derived from the leaf
index and the leaf count, so a proof cannot be replayed for another position.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

HASH_SIZE = hashlib.sha256().digest_size
_LEAF_PREFIX = b"\x00"
_NODE_PREFIX = b"\x01"


class MerkleError(ValueError):
    """Raised for malformed leaves, indices, hashes or proofs."""


@dataclass(frozen=True)
class MerkleTree:
    """All levels of a Merkle tree, from leaf hashes (first) to the root."""

    levels: tuple[tuple[bytes, ...], ...]

    @property
    def root(self) -> bytes:
        return self.levels[-1][0]

    @property
    def leaf_count(self) -> int:
        return len(self.levels[0])


@dataclass(frozen=True)
class InclusionProof:
    """Sibling hashes from a leaf up to the root, lowest level first."""

    leaf_index: int
    leaf_count: int
    siblings: tuple[bytes, ...]

    def __post_init__(self) -> None:
        _check_int(self.leaf_count, "leaf_count")
        if self.leaf_count < 1:
            raise MerkleError(f"leaf_count must be >= 1, got {self.leaf_count}")
        _check_index(self.leaf_index, self.leaf_count)
        if not isinstance(self.siblings, tuple):
            raise MerkleError("siblings must be a tuple of bytes")
        for position, sibling in enumerate(self.siblings):
            _check_hash(sibling, f"siblings[{position}]")


def leaf_hash(data: bytes) -> bytes:
    """Return the domain-separated hash of one leaf."""
    _check_leaf(data, "leaf")
    return hashlib.sha256(_LEAF_PREFIX + bytes(data)).digest()


def node_hash(left: bytes, right: bytes) -> bytes:
    """Return the domain-separated hash of two child hashes."""
    _check_hash(left, "left")
    _check_hash(right, "right")
    return hashlib.sha256(_NODE_PREFIX + left + right).digest()


def build_tree(leaves: Sequence[bytes]) -> MerkleTree:
    """Build the full tree for ``leaves``, which must be a non-empty sequence."""
    if isinstance(leaves, (bytes, bytearray, str)) or not isinstance(leaves, Sequence):
        raise MerkleError("leaves must be a sequence of bytes objects")
    if not leaves:
        raise MerkleError("cannot build a Merkle tree with no leaves")
    for position, leaf in enumerate(leaves):
        _check_leaf(leaf, f"leaves[{position}]")

    level = tuple(leaf_hash(leaf) for leaf in leaves)
    levels = [level]
    while len(level) > 1:
        parents = [node_hash(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            parents.append(level[-1])
        level = tuple(parents)
        levels.append(level)
    return MerkleTree(levels=tuple(levels))


def merkle_root(leaves: Sequence[bytes]) -> bytes:
    """Return the root hash of the tree over ``leaves``."""
    return build_tree(leaves).root


def generate_proof(tree: MerkleTree, leaf_index: int) -> InclusionProof:
    """Return the inclusion proof for the leaf at ``leaf_index`` in ``tree``."""
    if not isinstance(tree, MerkleTree):
        raise MerkleError("tree must be a MerkleTree")
    _check_index(leaf_index, tree.leaf_count)

    siblings: list[bytes] = []
    index = leaf_index
    for level in tree.levels[:-1]:
        sibling_index = index ^ 1
        if sibling_index < len(level):
            siblings.append(level[sibling_index])
        index //= 2
    return InclusionProof(
        leaf_index=leaf_index, leaf_count=tree.leaf_count, siblings=tuple(siblings)
    )


def verify_proof(leaf: bytes, proof: InclusionProof, root: bytes) -> bool:
    """Return whether ``leaf`` at ``proof.leaf_index`` hashes up to ``root``.

    Malformed arguments raise :class:`MerkleError`; a well-formed proof that
    does not match (wrong leaf, sibling, root or sibling count) returns False.
    """
    _check_leaf(leaf, "leaf")
    if not isinstance(proof, InclusionProof):
        raise MerkleError("proof must be an InclusionProof")
    _check_hash(root, "root")

    current = leaf_hash(leaf)
    index = proof.leaf_index
    size = proof.leaf_count
    remaining = list(proof.siblings)
    while size > 1:
        is_right_child = index % 2 == 1
        if is_right_child or index + 1 < size:
            if not remaining:
                return False
            sibling = remaining.pop(0)
            current = node_hash(sibling, current) if is_right_child else node_hash(current, sibling)
        index //= 2
        size = (size + 1) // 2
    return not remaining and current == root


def _check_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MerkleError(f"{name} must be an int, got {type(value).__name__}")


def _check_index(index: int, leaf_count: int) -> None:
    _check_int(index, "leaf_index")
    if not 0 <= index < leaf_count:
        raise MerkleError(f"leaf_index {index} out of range for {leaf_count} leaves")


def _check_leaf(data: object, name: str) -> None:
    if not isinstance(data, (bytes, bytearray)):
        raise MerkleError(f"{name} must be bytes, got {type(data).__name__}")


def _check_hash(value: object, name: str) -> None:
    if not isinstance(value, bytes) or len(value) != HASH_SIZE:
        raise MerkleError(f"{name} must be a {HASH_SIZE}-byte hash")
