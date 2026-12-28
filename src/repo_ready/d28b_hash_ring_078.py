"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-078).

``build_ring`` places ``replicas`` virtual nodes per physical node on a 64-bit
ring, using the first eight bytes of the SHA-256 digest of ``"<node>#<i>"`` as
each position.  ``locate`` maps a key to the first virtual node clockwise from
the key's hash (wrapping past the top of the ring), and ``assign`` does so for
many keys at once.  ``rebalance_diff`` reports which keys change owner when
moving from one ring to another.

Placement depends only on node names, replica count and keys, never on input
order or process state, so the same inputs always yield identical results.
Invalid input raises ``HashRingError``.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_REPLICAS = 64
MAX_REPLICAS = 4096
RING_SIZE = 1 << 64


class HashRingError(ValueError):
    """Raised when ring nodes, replica counts or keys are invalid."""


@dataclass(frozen=True)
class VirtualNode:
    """One point on the ring owned by physical node ``node``."""

    position: int
    node: str
    replica: int


@dataclass(frozen=True)
class HashRing:
    """An immutable ring; ``nodes`` are sorted and ``points`` sorted by position."""

    nodes: tuple[str, ...]
    replicas: int
    points: tuple[VirtualNode, ...]


@dataclass(frozen=True)
class KeyMove:
    """A key whose owner changes from ``source`` to ``target``."""

    key: str
    source: str
    target: str


@dataclass(frozen=True)
class RebalanceDiff:
    """Owner changes between two rings; ``moves`` are sorted by key."""

    moves: tuple[KeyMove, ...]
    total_keys: int

    @property
    def moved_fraction(self) -> float:
        """Share of keys that moved, or ``0.0`` when there were no keys."""
        return len(self.moves) / self.total_keys if self.total_keys else 0.0


def hash_position(value: str) -> int:
    """Return the ring position of ``value`` in ``[0, RING_SIZE)``."""
    if not isinstance(value, str):
        raise HashRingError(f"value must be a str, got {type(value).__name__}")
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def build_ring(nodes: Iterable[str], replicas: int = DEFAULT_REPLICAS) -> HashRing:
    """Build a ring with ``replicas`` virtual nodes for each name in ``nodes``.

    Node names must be non-empty, non-blank strings without duplicates.  An
    empty ``nodes`` yields an empty ring that owns no keys.
    """
    if isinstance(replicas, bool) or not isinstance(replicas, int):
        raise HashRingError(f"replicas must be an int, got {type(replicas).__name__}")
    if not 1 <= replicas <= MAX_REPLICAS:
        raise HashRingError(f"replicas must be between 1 and {MAX_REPLICAS}, got {replicas}")
    names = _validated_nodes(nodes)
    points = sorted(
        (VirtualNode(hash_position(f"{node}#{replica}"), node, replica)
         for node in names
         for replica in range(replicas)),
        key=lambda point: (point.position, point.node, point.replica),
    )
    return HashRing(nodes=names, replicas=replicas, points=tuple(points))


def locate(ring: HashRing, key: str) -> str:
    """Return the node owning ``key`` on ``ring``."""
    return assign(ring, [key])[key]


def assign(ring: HashRing, keys: Iterable[str]) -> dict[str, str]:
    """Map each distinct key in ``keys`` to its owning node, ordered by key."""
    if not isinstance(ring, HashRing):
        raise HashRingError(f"ring must be a HashRing, got {type(ring).__name__}")
    unique = _validated_keys(keys)
    if unique and not ring.points:
        raise HashRingError("ring has no nodes")
    positions = [point.position for point in ring.points]
    return {key: _owner(ring, positions, hash_position(key)) for key in unique}


def rebalance_diff(before: HashRing, after: HashRing, keys: Iterable[str]) -> RebalanceDiff:
    """Report every key in ``keys`` whose owner differs between the two rings."""
    unique = _validated_keys(keys)
    old = assign(before, unique)
    new = assign(after, unique)
    moves = tuple(KeyMove(key, old[key], new[key]) for key in unique if old[key] != new[key])
    return RebalanceDiff(moves=moves, total_keys=len(unique))


def _owner(ring: HashRing, positions: list[int], position: int) -> str:
    index = bisect_left(positions, position)
    return ring.points[index % len(ring.points)].node


def _iterate(values: object, label: str) -> Iterable[object]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise HashRingError(f"{label} must be an iterable of str, got {type(values).__name__}")
    return values


def _validated_nodes(nodes: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    for node in _iterate(nodes, "nodes"):
        if not isinstance(node, str):
            raise HashRingError(f"node names must be str, got {type(node).__name__}")
        if not node.strip():
            raise HashRingError("node names must not be empty or blank")
        if node in seen:
            raise HashRingError(f"duplicate node name {node!r}")
        seen.add(node)
    return tuple(sorted(seen))


def _validated_keys(keys: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted({_checked_key(key) for key in _iterate(keys, "keys")}))


def _checked_key(key: object) -> str:
    if not isinstance(key, str):
        raise HashRingError(f"keys must be str, got {type(key).__name__}")
    if not key:
        raise HashRingError("keys must not be empty")
    return key
