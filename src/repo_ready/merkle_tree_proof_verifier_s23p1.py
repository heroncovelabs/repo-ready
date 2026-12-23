"""Binary SHA-256 Merkle trees with inclusion proofs over ordered byte leaves.

The tree shape and hashing follow RFC 6962:

- a leaf hashes as ``SHA-256(0x00 || data)`` and an interior node as
  ``SHA-256(0x01 || left || right)``, so one can never pass for the other;
- nodes are paired left to right, and an unpaired last node moves up a level
  unchanged (it is never duplicated);
- the root of a tree with no leaves is ``SHA-256(b"")``.

Arguments of the wrong type raise ``TypeError``; arguments of the right type
with an unusable value raise ``MerkleError``.  A well-formed proof that simply
does not match the leaf or root makes ``verify_inclusion_proof`` return
``False``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

DIGEST_SIZE = 32

_LEAF_PREFIX = b"\x00"
_NODE_PREFIX = b"\x01"
_BYTE_TYPES = (bytes, bytearray, memoryview)


class MerkleError(ValueError):
    """Raised for an out-of-range index or size, or a wrong-length digest."""


@dataclass(frozen=True)
class InclusionProof:
    """Evidence that one leaf sits at ``leaf_index`` in a ``tree_size`` tree.

    ``siblings`` holds the 32-byte sibling hashes ordered from the leaf level
    up to just below the root.  Which side each sibling is on follows from
    ``leaf_index`` and ``tree_size``.
    """

    leaf_index: int
    tree_size: int
    siblings: tuple[bytes, ...]

    def __post_init__(self) -> None:
        _require_int(self.tree_size, "tree_size")
        _require_index(self.leaf_index, self.tree_size)
        if not isinstance(self.siblings, tuple):
            raise TypeError("siblings must be a tuple")
        for position, sibling in enumerate(self.siblings):
            _require_digest(sibling, f"siblings[{position}]")


def hash_leaf(data: bytes) -> bytes:
    """Return the 32-byte leaf hash of ``data``."""
    _require_bytes(data, "leaf")
    digest = hashlib.sha256(_LEAF_PREFIX)
    digest.update(bytes(data))
    return digest.digest()


def merkle_root(leaves: Sequence[bytes]) -> bytes:
    """Return the 32-byte Merkle root of ``leaves`` in the order given."""
    level = _hash_leaves(leaves)
    if not level:
        return hashlib.sha256(b"").digest()
    while len(level) > 1:
        level = _parent_level(level)
    return level[0]


def generate_inclusion_proof(
    leaves: Sequence[bytes], leaf_index: int
) -> InclusionProof:
    """Return the inclusion proof for ``leaves[leaf_index]``.

    Negative indexes are not accepted, and no index is valid for an empty tree.
    """
    level = _hash_leaves(leaves)
    tree_size = len(level)
    _require_index(leaf_index, tree_size)

    siblings: list[bytes] = []
    position = leaf_index
    while len(level) > 1:
        sibling = position ^ 1
        if sibling < len(level):
            siblings.append(level[sibling])
        level = _parent_level(level)
        position //= 2
    return InclusionProof(leaf_index, tree_size, tuple(siblings))


def verify_inclusion_proof(leaf: bytes, proof: InclusionProof, root: bytes) -> bool:
    """Return whether ``proof`` places ``leaf`` under ``root``.

    The number of siblings must be exactly what ``proof.leaf_index`` and
    ``proof.tree_size`` call for.  ``root`` must come from a trusted source,
    together with the tree size if the size matters to the caller.
    """
    if not isinstance(proof, InclusionProof):
        raise TypeError("proof must be an InclusionProof")
    _require_digest(root, "root")
    current = hash_leaf(leaf)

    remaining = iter(proof.siblings)
    position = proof.leaf_index
    width = proof.tree_size
    while width > 1:
        # The last node of an odd-width level has no sibling and moves up as is.
        if position ^ 1 < width:
            sibling = next(remaining, None)
            if sibling is None:
                return False
            if position % 2:
                current = _hash_node(sibling, current)
            else:
                current = _hash_node(current, sibling)
        position //= 2
        width = (width + 1) // 2
    return next(remaining, None) is None and current == root


def _hash_node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_NODE_PREFIX + left + right).digest()


def _hash_leaves(leaves: Sequence[bytes]) -> list[bytes]:
    # A lone str or bytes value is itself a sequence, so refuse it explicitly.
    if isinstance(leaves, (str, *_BYTE_TYPES)) or not isinstance(leaves, Sequence):
        raise TypeError("leaves must be a sequence of byte strings")
    return [hash_leaf(leaf) for leaf in leaves]


def _parent_level(level: list[bytes]) -> list[bytes]:
    parents = [_hash_node(a, b) for a, b in zip(level[::2], level[1::2])]
    if len(level) % 2:
        parents.append(level[-1])
    return parents


def _require_bytes(value: object, label: str) -> None:
    if not isinstance(value, _BYTE_TYPES):
        raise TypeError(f"{label} must be bytes-like, not {type(value).__name__}")


def _require_digest(value: object, label: str) -> None:
    if not isinstance(value, bytes):
        raise TypeError(f"{label} must be bytes, not {type(value).__name__}")
    if len(value) != DIGEST_SIZE:
        raise MerkleError(f"{label} must be {DIGEST_SIZE} bytes, not {len(value)}")


def _require_int(value: object, label: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{label} must be an int, not {type(value).__name__}")


def _require_index(leaf_index: int, tree_size: int) -> None:
    _require_int(leaf_index, "leaf_index")
    if not 0 <= leaf_index < tree_size:
        raise MerkleError(
            f"leaf_index {leaf_index} is out of range for tree_size {tree_size}"
        )
