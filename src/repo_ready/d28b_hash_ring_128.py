"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-128).

A :class:`HashRing` places every node at ``replicas`` points (virtual nodes) on
a 128-bit ring.  A key belongs to the first virtual node at or after the key's
own position, wrapping around past the top of the ring.  Positions come from
BLAKE2b with a 16-byte digest, so placement is identical across processes,
platforms and Python versions (unlike the salted built-in :func:`hash`).

:func:`rebalance` compares two rings over a set of keys and reports which keys
move, which is the cost of adding or removing nodes.

Inputs are validated strictly: invalid values raise :class:`HashRingError`.
Results are ordered deterministically (nodes and keys sorted, virtual nodes by
position), never by insertion order.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass, field

RING_BITS = 128
RING_SIZE = 1 << RING_BITS
DEFAULT_REPLICAS = 64
MAX_REPLICAS = 1024


class HashRingError(ValueError):
    """Raised for malformed nodes, keys, replica counts or empty rings."""


def hash_key(key: str) -> int:
    """Return the ring position of ``key`` in ``[0, RING_SIZE)``."""
    if not isinstance(key, str):
        raise HashRingError(f"key must be a string, got {type(key).__name__}")
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=RING_BITS // 8).digest()
    return int.from_bytes(digest, "big")


@dataclass(frozen=True, order=True)
class VirtualNode:
    """One point on the ring owned by ``node``; orders by position first."""

    position: int
    node: str
    replica: int


@dataclass(frozen=True)
class HashRing:
    """An immutable ring of ``nodes``, each placed at ``replicas`` points.

    ``nodes`` are stored sorted; duplicates, non-strings, empty names and names
    with surrounding whitespace are rejected.  A ring may be empty, but looking
    up a key on an empty ring raises :class:`HashRingError`.
    """

    nodes: tuple[str, ...] = ()
    replicas: int = DEFAULT_REPLICAS
    vnodes: tuple[VirtualNode, ...] = field(init=False, repr=False, compare=False)
    _positions: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        nodes = _validate_nodes(self.nodes)
        replicas = _validate_replicas(self.replicas)
        vnodes = tuple(
            sorted(
                VirtualNode(hash_key(f"{node}#{replica}"), node, replica)
                for node in nodes
                for replica in range(replicas)
            )
        )
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "vnodes", vnodes)
        object.__setattr__(self, "_positions", tuple(vnode.position for vnode in vnodes))

    def locate(self, key: str) -> str:
        """Return the node that owns ``key``."""
        position = hash_key(key)
        if not self.vnodes:
            raise HashRingError("cannot locate a key on an empty ring")
        index = bisect_left(self._positions, position)
        return self.vnodes[index % len(self.vnodes)].node

    def assign(self, keys: Iterable[str]) -> dict[str, str]:
        """Map each distinct key to its node, in sorted key order."""
        return {key: self.locate(key) for key in _validate_keys(keys)}

    def with_nodes(self, nodes: Iterable[str]) -> HashRing:
        """Return a ring with the same replica count and the given nodes."""
        return HashRing(tuple(nodes), self.replicas)


@dataclass(frozen=True)
class Move:
    """A key whose owner changes from ``source`` to ``target``."""

    key: str
    source: str
    target: str


@dataclass(frozen=True)
class RebalanceDiff:
    """The keys that move between two rings, sorted by key."""

    moves: tuple[Move, ...]
    unchanged: int

    @property
    def total(self) -> int:
        """Number of distinct keys compared."""
        return len(self.moves) + self.unchanged

    @property
    def moved_fraction(self) -> float:
        """Share of keys that move; ``0.0`` when no keys were compared."""
        return len(self.moves) / self.total if self.total else 0.0


def rebalance(before: HashRing, after: HashRing, keys: Iterable[str]) -> RebalanceDiff:
    """Report which of ``keys`` change owner when ``before`` becomes ``after``."""
    for name, ring in (("before", before), ("after", after)):
        if not isinstance(ring, HashRing):
            raise HashRingError(f"{name} must be a HashRing, got {type(ring).__name__}")
    moves = []
    unchanged = 0
    for key in _validate_keys(keys):
        source, target = before.locate(key), after.locate(key)
        if source == target:
            unchanged += 1
        else:
            moves.append(Move(key, source, target))
    return RebalanceDiff(tuple(moves), unchanged)


def _validate_nodes(nodes: object) -> tuple[str, ...]:
    if isinstance(nodes, (str, bytes)) or not isinstance(nodes, Iterable):
        raise HashRingError("nodes must be an iterable of strings")
    result = []
    for node in nodes:
        if not isinstance(node, str):
            raise HashRingError(f"node must be a string, got {type(node).__name__}")
        if not node or node != node.strip():
            raise HashRingError(f"node name must be non-empty without surrounding whitespace: {node!r}")
        result.append(node)
    if len(set(result)) != len(result):
        raise HashRingError("node names must be unique")
    return tuple(sorted(result))


def _validate_replicas(replicas: object) -> int:
    if isinstance(replicas, bool) or not isinstance(replicas, int):
        raise HashRingError(f"replicas must be an integer, got {type(replicas).__name__}")
    if not 1 <= replicas <= MAX_REPLICAS:
        raise HashRingError(f"replicas must be between 1 and {MAX_REPLICAS}, got {replicas}")
    return replicas


def _validate_keys(keys: object) -> list[str]:
    if isinstance(keys, (str, bytes)) or not isinstance(keys, Iterable):
        raise HashRingError("keys must be an iterable of strings")
    result = set()
    for key in keys:
        if not isinstance(key, str):
            raise HashRingError(f"key must be a string, got {type(key).__name__}")
        result.add(key)
    return sorted(result)
