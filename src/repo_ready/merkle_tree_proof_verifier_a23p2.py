"""Binary SHA-256 Merkle trees with deterministic inclusion proofs.

The tree layout and hashing follow RFC 6962 / RFC 9162:

* leaf hash: ``SHA-256(0x00 || leaf)``
* node hash: ``SHA-256(0x01 || left || right)``
* a tree of ``n > 1`` leaves is split at ``k``, the largest power of two
  strictly less than ``n``; the left subtree holds leaves ``[0, k)``.

The domain-separation prefixes keep leaf and interior hashes distinct, and
the split rule never duplicates nodes, so a proof for one tree cannot be
replayed against a different leaf sequence of the same root.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

HASH_SIZE = 32
LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"


class MerkleError(ValueError):
    """Raised for invalid leaves, indices, hashes or proofs."""


@dataclass(frozen=True)
class InclusionProof:
    """Audit path proving that leaf ``leaf_index`` belongs to a tree of ``tree_size`` leaves.

    ``siblings`` lists sibling subtree hashes ordered from the leaf up to the root.
    """

    leaf_index: int
    tree_size: int
    siblings: tuple[bytes, ...]

    def __post_init__(self) -> None:
        if not _is_int(self.tree_size) or self.tree_size < 1:
            raise MerkleError(f"tree_size must be a positive integer, got {self.tree_size!r}")
        _check_index(self.leaf_index, self.tree_size)
        if not isinstance(self.siblings, tuple):
            raise MerkleError("siblings must be a tuple of hashes")
        for sibling in self.siblings:
            _check_hash(sibling, "sibling")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation with hex-encoded hashes."""
        return {
            "leaf_index": self.leaf_index,
            "tree_size": self.tree_size,
            "siblings": [sibling.hex() for sibling in self.siblings],
        }


def hash_leaf(leaf: bytes) -> bytes:
    """Return the domain-separated hash of a single leaf."""
    _check_leaf(leaf)
    return hashlib.sha256(LEAF_PREFIX + bytes(leaf)).digest()


def hash_node(left: bytes, right: bytes) -> bytes:
    """Return the domain-separated hash of two child hashes."""
    _check_hash(left, "left")
    _check_hash(right, "right")
    return hashlib.sha256(NODE_PREFIX + left + right).digest()


def merkle_root(leaves: Sequence[bytes]) -> bytes:
    """Return the Merkle root of a non-empty ordered sequence of leaves."""
    return _subtree_root(_leaf_hashes(leaves))


def build_proof(leaves: Sequence[bytes], leaf_index: int) -> InclusionProof:
    """Return the inclusion proof for ``leaves[leaf_index]``."""
    hashes = _leaf_hashes(leaves)
    _check_index(leaf_index, len(hashes))
    return InclusionProof(
        leaf_index=leaf_index,
        tree_size=len(hashes),
        siblings=tuple(_audit_path(leaf_index, hashes)),
    )


def root_from_proof(leaf: bytes, proof: InclusionProof) -> bytes:
    """Recompute the root implied by ``leaf`` and ``proof``.

    Raises :class:`MerkleError` if the proof length does not match its tree shape.
    """
    if not isinstance(proof, InclusionProof):
        raise MerkleError("proof must be an InclusionProof")
    node = hash_leaf(leaf)
    index = proof.leaf_index
    last = proof.tree_size - 1
    for sibling in proof.siblings:
        if last == 0:
            raise MerkleError("proof has more siblings than the tree height allows")
        if index % 2 == 1 or index == last:
            node = hash_node(sibling, node)
            # A rightmost node without a sibling is promoted unchanged; skip those levels.
            while index % 2 == 0 and index != 0:
                index >>= 1
                last >>= 1
        else:
            node = hash_node(node, sibling)
        index >>= 1
        last >>= 1
    if last != 0:
        raise MerkleError("proof has fewer siblings than the tree height requires")
    return node


def verify_proof(leaf: bytes, proof: InclusionProof, root: bytes) -> bool:
    """Return True if ``proof`` shows ``leaf`` is included in the tree with ``root``.

    Malformed input (wrong types, bad hash sizes, mis-sized proofs) raises
    :class:`MerkleError`; a well-formed proof that does not match returns False.
    """
    _check_hash(root, "root")
    return root_from_proof(leaf, proof) == root


def _leaf_hashes(leaves: Sequence[bytes]) -> list[bytes]:
    if isinstance(leaves, (bytes, bytearray, memoryview, str)) or not isinstance(leaves, Sequence):
        raise MerkleError("leaves must be a sequence of bytes values")
    if not leaves:
        raise MerkleError("leaves must not be empty")
    return [hash_leaf(leaf) for leaf in leaves]


def _split_point(size: int) -> int:
    """Largest power of two strictly less than ``size`` (``size >= 2``)."""
    return 1 << ((size - 1).bit_length() - 1)


def _subtree_root(hashes: Sequence[bytes]) -> bytes:
    if len(hashes) == 1:
        return hashes[0]
    k = _split_point(len(hashes))
    return hash_node(_subtree_root(hashes[:k]), _subtree_root(hashes[k:]))


def _audit_path(index: int, hashes: Sequence[bytes]) -> list[bytes]:
    if len(hashes) == 1:
        return []
    k = _split_point(len(hashes))
    if index < k:
        return _audit_path(index, hashes[:k]) + [_subtree_root(hashes[k:])]
    return _audit_path(index - k, hashes[k:]) + [_subtree_root(hashes[:k])]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_leaf(leaf: object) -> None:
    if not isinstance(leaf, (bytes, bytearray)):
        raise MerkleError(f"leaf must be bytes, got {type(leaf).__name__}")


def _check_hash(value: object, name: str) -> None:
    if not isinstance(value, bytes) or len(value) != HASH_SIZE:
        raise MerkleError(f"{name} must be {HASH_SIZE} bytes")


def _check_index(index: object, size: int) -> None:
    if not _is_int(index):
        raise MerkleError(f"leaf_index must be an integer, got {type(index).__name__}")
    if not 0 <= index < size:
        raise MerkleError(f"leaf_index {index} out of range for {size} leaves")
