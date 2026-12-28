"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-018).

``build_ring`` places ``replicas`` virtual nodes per physical node on a 64-bit
ring.  Positions come from the first eight bytes of the SHA-256 digest of
``"<node>#<replica>"`` (keys hash the same way), so placement never depends on
``PYTHONHASHSEED``, input order, or the platform.  Virtual nodes are sorted by
``(position, node, replica)``, which also breaks the rare position collision
deterministically.

A key belongs to the first virtual node clockwise from its hash, wrapping
past the top of the ring.  ``rebalance_diff`` compares two rings over the
same keys and reports, sorted by key, every key whose owner changed.

Malformed input raises ``HashRingError`` (a ``ValueError``).
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass

RING_SIZE = 1 << 64
DEFAULT_REPLICAS = 64
MAX_REPLICAS = 4096


class HashRingError(ValueError):
    """Raised when nodes, keys, or the replica count are malformed."""


@dataclass(frozen=True)
class VirtualNode:
    """One point on the ring owned by a physical node."""

    position: int
    node: str
    replica: int


@dataclass(frozen=True)
class HashRing:
    """An immutable ring; build it with ``build_ring``.

    ``nodes`` is sorted; ``points`` is sorted by ``(position, node, replica)``.
    """

    nodes: tuple[str, ...]
    replicas: int
    points: tuple[VirtualNode, ...]

    def locate(self, key: str) -> str:
        """Return the node that owns ``key``."""
        _check_name(key, "key")
        index = bisect_left(self.points, hash_key(key), key=lambda point: point.position)
        index %= len(self.points)
        return self.points[index].node


@dataclass(frozen=True)
class Move:
    """A key whose owner differs between two rings."""

    key: str
    source: str
    target: str


@dataclass(frozen=True)
class RebalanceDiff:
    """Owner changes between two rings; ``moves`` is sorted by key."""

    moves: tuple[Move, ...]
    total_keys: int

    @property
    def moved_fraction(self) -> float:
        """Share of keys that changed owner (``0.0`` when there are no keys)."""
        return len(self.moves) / self.total_keys if self.total_keys else 0.0


def hash_key(value: str) -> int:
    """Map ``value`` to a stable position in ``[0, RING_SIZE)``."""
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def build_ring(nodes: Iterable[str], replicas: int = DEFAULT_REPLICAS) -> HashRing:
    """Build a ring with ``replicas`` virtual nodes for each node.

    ``nodes`` must be a non-empty collection of unique, non-empty strings;
    ``replicas`` must be an int in ``[1, MAX_REPLICAS]``.
    """
    if isinstance(nodes, str):
        raise HashRingError("nodes must be a collection of strings, not a string")
    if isinstance(replicas, bool) or not isinstance(replicas, int):
        raise HashRingError("replicas must be an int")
    if not 1 <= replicas <= MAX_REPLICAS:
        raise HashRingError(f"replicas must be between 1 and {MAX_REPLICAS}")
    names = list(nodes)
    if not names:
        raise HashRingError("nodes must not be empty")
    for name in names:
        _check_name(name, "node")
    if len(set(names)) != len(names):
        raise HashRingError("nodes must be unique")
    points = sorted(
        (
            VirtualNode(hash_key(f"{name}#{replica}"), name, replica)
            for name in names
            for replica in range(replicas)
        ),
        key=lambda point: (point.position, point.node, point.replica),
    )
    return HashRing(tuple(sorted(names)), replicas, tuple(points))


def place_keys(ring: HashRing, keys: Iterable[str]) -> dict[str, str]:
    """Map each distinct key to its owning node, in sorted key order."""
    return {key: ring.locate(key) for key in _unique_keys(keys)}


def rebalance_diff(before: HashRing, after: HashRing, keys: Iterable[str]) -> RebalanceDiff:
    """Report which of ``keys`` change owner when ``before`` becomes ``after``."""
    unique = _unique_keys(keys)
    moves = []
    for key in unique:
        source, target = before.locate(key), after.locate(key)
        if source != target:
            moves.append(Move(key, source, target))
    return RebalanceDiff(tuple(moves), len(unique))


def _unique_keys(keys: Iterable[str]) -> list[str]:
    if isinstance(keys, str):
        raise HashRingError("keys must be a collection of strings, not a string")
    values = list(keys)
    for key in values:
        _check_name(key, "key")
    return sorted(set(values))


def _check_name(value: object, label: str) -> None:
    if not isinstance(value, str):
        raise HashRingError(f"{label} must be a string")
    if not value:
        raise HashRingError(f"{label} must not be empty")
