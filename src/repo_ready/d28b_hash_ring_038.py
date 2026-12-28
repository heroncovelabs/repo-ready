"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-038).

``build_ring`` places ``replicas`` virtual nodes per physical node on a 64-bit
ring.  Positions come from SHA-256, so placement is identical across processes
and platforms (unlike the salted built-in ``hash``).  Virtual nodes are sorted
by ``(position, node, replica)``, which keeps the ring stable even if two
positions collide and makes it independent of the order nodes were supplied.

``HashRing.locate`` maps a key to the first virtual node at or after the key's
position, wrapping around at the end of the ring.  ``rebalance_diff`` reports
which keys change owner when a ring is replaced by another one.

Invalid input raises ``HashRingError`` (a ``ValueError``).
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass, field

DEFAULT_REPLICAS = 100
MAX_REPLICAS = 10_000
RING_SIZE = 1 << 64


class HashRingError(ValueError):
    """Raised for malformed nodes, keys, replica counts, or empty rings."""


def hash_position(value: str) -> int:
    """Return the ring position of ``value``: a 64-bit int from SHA-256."""
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass(frozen=True, order=True)
class VirtualNode:
    """One point on the ring owned by a physical node."""

    position: int
    node: str
    replica: int


@dataclass(frozen=True)
class HashRing:
    """An immutable ring of virtual nodes sorted by position."""

    vnodes: tuple[VirtualNode, ...]
    replicas: int
    _positions: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_positions", tuple(v.position for v in self.vnodes))

    @property
    def nodes(self) -> tuple[str, ...]:
        """Sorted physical node names on the ring."""
        return tuple(sorted({v.node for v in self.vnodes}))

    def owner_at(self, position: int) -> str:
        """Return the node of the first virtual node at or after ``position``."""
        if isinstance(position, bool) or not isinstance(position, int):
            raise HashRingError("position must be an int")
        if not 0 <= position < RING_SIZE:
            raise HashRingError("position must be in [0, 2**64)")
        if not self.vnodes:
            raise HashRingError("ring has no nodes")
        index = bisect_left(self._positions, position)
        return self.vnodes[index % len(self.vnodes)].node

    def locate(self, key: str) -> str:
        """Return the node that owns ``key``."""
        _check_key(key)
        return self.owner_at(hash_position(key))

    def place(self, keys: Iterable[str]) -> dict[str, str]:
        """Map each distinct key to its owner, ordered by key."""
        return {key: self.locate(key) for key in _sorted_keys(keys)}


@dataclass(frozen=True)
class KeyMove:
    """A key whose owner changes between two rings."""

    key: str
    source: str
    target: str


@dataclass(frozen=True)
class RebalanceDiff:
    """Changes between two rings for a fixed set of keys.

    ``added_nodes``/``removed_nodes`` are sorted node names; ``moves`` is
    sorted by key; ``total_keys`` counts the distinct keys considered.
    """

    added_nodes: tuple[str, ...]
    removed_nodes: tuple[str, ...]
    moves: tuple[KeyMove, ...]
    total_keys: int

    @property
    def moved_fraction(self) -> float:
        """Share of keys that changed owner (0.0 when there are no keys)."""
        return len(self.moves) / self.total_keys if self.total_keys else 0.0


def build_ring(nodes: Iterable[str], replicas: int = DEFAULT_REPLICAS) -> HashRing:
    """Build a ring with ``replicas`` virtual nodes for each distinct node.

    An empty ``nodes`` yields an empty ring, which can be compared with
    ``rebalance_diff`` but cannot ``locate`` keys.
    """
    if isinstance(replicas, bool) or not isinstance(replicas, int):
        raise HashRingError("replicas must be an int")
    if not 1 <= replicas <= MAX_REPLICAS:
        raise HashRingError(f"replicas must be between 1 and {MAX_REPLICAS}")
    if isinstance(nodes, str):
        raise HashRingError("nodes must be an iterable of strings, not a string")
    names = list(nodes)
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise HashRingError("node names must be non-empty strings")
    if len(set(names)) != len(names):
        raise HashRingError("node names must be unique")
    vnodes = sorted(
        VirtualNode(hash_position(f"{name}#{replica}"), name, replica)
        for name in names
        for replica in range(replicas)
    )
    return HashRing(tuple(vnodes), replicas)


def rebalance_diff(before: HashRing, after: HashRing, keys: Iterable[str]) -> RebalanceDiff:
    """Report node changes and which ``keys`` move from ``before`` to ``after``."""
    if not isinstance(before, HashRing) or not isinstance(after, HashRing):
        raise HashRingError("before and after must be HashRing instances")
    old_nodes, new_nodes = set(before.nodes), set(after.nodes)
    placed_before = before.place(keys)
    placed_after = after.place(placed_before)
    moves = tuple(
        KeyMove(key, source, placed_after[key])
        for key, source in placed_before.items()
        if source != placed_after[key]
    )
    return RebalanceDiff(
        added_nodes=tuple(sorted(new_nodes - old_nodes)),
        removed_nodes=tuple(sorted(old_nodes - new_nodes)),
        moves=moves,
        total_keys=len(placed_before),
    )


def _check_key(key: object) -> None:
    if not isinstance(key, str):
        raise HashRingError("keys must be strings")


def _sorted_keys(keys: Iterable[str]) -> list[str]:
    if isinstance(keys, str):
        raise HashRingError("keys must be an iterable of strings, not a string")
    distinct: set[str] = set()
    for key in keys:
        _check_key(key)
        distinct.add(key)
    return sorted(distinct)
