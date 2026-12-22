"""Binary SHA-256 Merkle trees with deterministic inclusion proofs.

The tree follows the Certificate Transparency construction (RFC 6962 /
RFC 9162): leaves and interior nodes are domain-separated so a leaf can
never be confused with a node, and an unbalanced tree splits at the largest
power of two below its size instead of duplicating the last leaf::

    leaf hash  = SHA-256(0x00 || leaf)
    node hash  = SHA-256(0x01 || left || right)
    empty root = SHA-256(b"")

:func:`merkle_root` computes the root over ordered byte leaves,
:func:`build_proof` produces an :class:`InclusionProof` (sibling hashes
ordered from the leaf up to the root) and :func:`verify_proof` checks one.
Malformed input raises :class:`MerkleError`; a well-formed proof that simply
does not match the root makes :func:`verify_proof` return ``False``.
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
class InclusionProof:
    """Proof that the leaf at ``leaf_index`` belongs to a tree of ``tree_size``."""

    leaf_index: int
    tree_size: int
    path: tuple[bytes, ...]

    def __post_init__(self) -> None:
        _check_int(self.tree_size, "tree_size")
        _check_index(self.leaf_index, self.tree_size)
        if not isinstance(self.path, tuple):
            raise MerkleError("path must be a tuple of hashes")
        for position, sibling in enumerate(self.path):
            _check_hash(sibling, f"path[{position}]")


def hash_leaf(leaf: bytes) -> bytes:
    """Return the domain-separated hash of a single leaf."""
    return _leaf_digest(leaf, "leaf")


def hash_node(left: bytes, right: bytes) -> bytes:
    """Return the domain-separated hash of two child hashes."""
    _check_hash(left, "left")
    _check_hash(right, "right")
    return hashlib.sha256(_NODE_PREFIX + left + right).digest()


def merkle_root(leaves: Sequence[bytes]) -> bytes:
    """Return the Merkle tree hash of ``leaves`` (``SHA-256(b"")`` if empty)."""
    hashes = _leaf_hashes(leaves)
    if not hashes:
        return hashlib.sha256(b"").digest()
    return _subtree_root(hashes)


def build_proof(leaves: Sequence[bytes], leaf_index: int) -> InclusionProof:
    """Return the inclusion proof for ``leaves[leaf_index]``."""
    hashes = _leaf_hashes(leaves)
    _check_index(leaf_index, len(hashes))
    path = tuple(reversed(_audit_path(leaf_index, hashes)))
    return InclusionProof(leaf_index=leaf_index, tree_size=len(hashes), path=path)


def verify_proof(leaf: bytes, proof: InclusionProof, root: bytes) -> bool:
    """Return whether ``proof`` shows ``leaf`` is included under ``root``."""
    if not isinstance(proof, InclusionProof):
        raise MerkleError("proof must be an InclusionProof")
    _check_hash(root, "root")
    return _root_from_path(hash_leaf(leaf), proof) == root


def _root_from_path(leaf_hash: bytes, proof: InclusionProof) -> bytes | None:
    # RFC 9162 section 2.1.3.2; returns None when the path has the wrong shape.
    index = proof.leaf_index
    last = proof.tree_size - 1
    current = leaf_hash
    for sibling in proof.path:
        if last == 0:
            return None
        if index & 1 or index == last:
            current = hash_node(sibling, current)
            while not index & 1 and index != 0:
                index >>= 1
                last >>= 1
        else:
            current = hash_node(current, sibling)
        index >>= 1
        last >>= 1
    return current if last == 0 else None


def _audit_path(index: int, hashes: list[bytes]) -> list[bytes]:
    # Siblings ordered from the root down; the caller reverses them.
    if len(hashes) == 1:
        return []
    split = _split_point(len(hashes))
    if index < split:
        return [_subtree_root(hashes[split:])] + _audit_path(index, hashes[:split])
    return [_subtree_root(hashes[:split])] + _audit_path(index - split, hashes[split:])


def _subtree_root(hashes: list[bytes]) -> bytes:
    if len(hashes) == 1:
        return hashes[0]
    split = _split_point(len(hashes))
    return hash_node(_subtree_root(hashes[:split]), _subtree_root(hashes[split:]))


def _split_point(size: int) -> int:
    """Largest power of two strictly less than ``size`` (``size >= 2``)."""
    return 1 << ((size - 1).bit_length() - 1)


def _leaf_hashes(leaves: Sequence[bytes]) -> list[bytes]:
    if isinstance(leaves, (str, bytes, bytearray, memoryview)) or not isinstance(
        leaves, Sequence
    ):
        raise MerkleError("leaves must be a sequence of bytes")
    return [_leaf_digest(leaf, f"leaves[{position}]") for position, leaf in enumerate(leaves)]


def _leaf_digest(leaf: object, name: str) -> bytes:
    if not isinstance(leaf, (bytes, bytearray)):
        raise MerkleError(f"{name} must be bytes, got {type(leaf).__name__}")
    return hashlib.sha256(_LEAF_PREFIX + bytes(leaf)).digest()


def _check_hash(value: object, name: str) -> None:
    if not isinstance(value, bytes) or len(value) != HASH_SIZE:
        raise MerkleError(f"{name} must be a {HASH_SIZE}-byte hash")


def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MerkleError(f"{name} must be an int")
    return value


def _check_index(index: object, size: int) -> None:
    if not 0 <= _check_int(index, "leaf_index") < size:
        raise MerkleError(f"leaf_index {index} out of range for {size} leaves")
