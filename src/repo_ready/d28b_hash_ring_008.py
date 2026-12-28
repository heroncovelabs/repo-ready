"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-008).

Pure standard library.  :func:`build_ring` places ``replicas`` virtual nodes
per physical node on a 64-bit ring.  Positions come from the first eight bytes
of the SHA-256 digest of ``"<node>\\x00<replica>"``, so placement depends only
on the node names and the replica count, never on input order, the Python
hash seed or the platform.  Virtual nodes are ordered by
``(position, node, replica)``, which also breaks the (astronomically unlikely)
tie of two virtual nodes sharing a position.

A key belongs to the first virtual node at or after the key's own position,
wrapping around to the start of the ring.  :func:`place_keys` maps many keys
at once and :func:`rebalance_diff` reports which keys move between two rings,
for example after adding or removing a node::

    before = build_ring(["cache-a", "cache-b"])
    after = build_ring(["cache-a", "cache-b", "cache-c"])
    diff = rebalance_diff(before, after, ["user:1", "user:2", "user:3"])
    for move in diff.moves:
        print(move.key, move.source, "->", move.target)

Invalid input raises :class:`HashRingError`.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass

RING_SIZE = 2**64
DEFAULT_REPLICAS = 64
MAX_REPLICAS = 4096


class HashRingError(ValueError):
    """Raised for malformed nodes, keys or ring parameters."""


def hash_position(text: str) -> int:
    """Return the ring position of ``text``, an integer in ``[0, RING_SIZE)``."""
    if not isinstance(text, str):
        raise HashRingError(f"expected a string to hash, got {type(text).__name__}")
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass(frozen=True, order=True)
class VirtualNode:
    """One replica of a physical node placed on the ring."""

    position: int
    node: str
    replica: int


@dataclass(frozen=True)
class KeyMove:
    """A key whose owner differs between two rings."""

    key: str
    source: str
    target: str


@dataclass(frozen=True)
class RebalanceDiff:
    """Key movement between two rings, with moves sorted by key."""

    moves: tuple[KeyMove, ...]
    unchanged: int

    @property
    def total(self) -> int:
        """Number of keys compared."""
        return len(self.moves) + self.unchanged

    @property
    def moved_fraction(self) -> float:
        """Share of compared keys that moved; ``0.0`` when no keys were given."""
        return len(self.moves) / self.total if self.total else 0.0


@dataclass(frozen=True)
class HashRing:
    """An immutable ring; build it with :func:`build_ring`."""

    nodes: tuple[str, ...]
    replicas: int
    vnodes: tuple[VirtualNode, ...]

    def locate(self, key: str) -> str:
        """Return the node that owns ``key``."""
        position = hash_position(_validate_key(key))
        index = bisect_left(self.vnodes, position, key=lambda vnode: vnode.position)
        index %= len(self.vnodes)
        return self.vnodes[index].node


def build_ring(nodes: Iterable[str], replicas: int = DEFAULT_REPLICAS) -> HashRing:
    """Build a ring with ``replicas`` virtual nodes for each of ``nodes``.

    Node names must be unique, non-blank strings without surrounding
    whitespace or control characters.  ``replicas`` must be an integer in
    ``[1, MAX_REPLICAS]``.
    """
    if isinstance(replicas, bool) or not isinstance(replicas, int):
        raise HashRingError("replicas must be an integer")
    if not 1 <= replicas <= MAX_REPLICAS:
        raise HashRingError(f"replicas must be between 1 and {MAX_REPLICAS}, got {replicas}")
    if isinstance(nodes, (str, bytes)) or not isinstance(nodes, Iterable):
        raise HashRingError("nodes must be an iterable of node names")

    names: list[str] = []
    for node in nodes:
        if not isinstance(node, str):
            raise HashRingError(f"node names must be strings, got {type(node).__name__}")
        if not node or node != node.strip():
            raise HashRingError(f"node name must be non-blank without surrounding whitespace: {node!r}")
        if any(not char.isprintable() for char in node):
            raise HashRingError(f"node name must not contain control characters: {node!r}")
        if node in names:
            raise HashRingError(f"duplicate node name: {node!r}")
        names.append(node)
    if not names:
        raise HashRingError("a ring needs at least one node")

    vnodes = sorted(
        VirtualNode(hash_position(f"{node}\x00{replica}"), node, replica)
        for node in names
        for replica in range(replicas)
    )
    return HashRing(nodes=tuple(sorted(names)), replicas=replicas, vnodes=tuple(vnodes))


def place_keys(ring: HashRing, keys: Iterable[str]) -> dict[str, str]:
    """Map each of ``keys`` to its owning node, in sorted key order."""
    _validate_ring(ring)
    return {key: ring.locate(key) for key in _validate_keys(keys)}


def rebalance_diff(before: HashRing, after: HashRing, keys: Iterable[str]) -> RebalanceDiff:
    """Compare the owners of ``keys`` on ``before`` and ``after``."""
    _validate_ring(before)
    _validate_ring(after)
    moves: list[KeyMove] = []
    unchanged = 0
    for key in _validate_keys(keys):
        source, target = before.locate(key), after.locate(key)
        if source == target:
            unchanged += 1
        else:
            moves.append(KeyMove(key, source, target))
    return RebalanceDiff(moves=tuple(moves), unchanged=unchanged)


def _validate_ring(ring: object) -> None:
    if not isinstance(ring, HashRing) or not ring.vnodes:
        raise HashRingError("expected a non-empty HashRing built with build_ring()")


def _validate_key(key: object) -> str:
    if not isinstance(key, str):
        raise HashRingError(f"keys must be strings, got {type(key).__name__}")
    return key


def _validate_keys(keys: Iterable[str]) -> list[str]:
    if isinstance(keys, (str, bytes)) or not isinstance(keys, Iterable):
        raise HashRingError("keys must be an iterable of strings")
    validated = [_validate_key(key) for key in keys]
    if len(set(validated)) != len(validated):
        raise HashRingError("keys must be unique")
    return sorted(validated)
