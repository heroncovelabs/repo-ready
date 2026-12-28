"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-068).

Each node is placed on a 64-bit ring ``replicas`` times using SHA-256, so
placement is identical across processes and platforms (unlike ``hash()``).
A key belongs to the first virtual node at or after its own hash position,
wrapping around to the start of the ring. ``rebalance_diff`` reports which
keys move when the ring changes.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass, field

DEFAULT_REPLICAS = 64
MAX_REPLICAS = 4096
RING_BITS = 64


class HashRingError(ValueError):
    """Raised when ring inputs are malformed."""


def ring_position(label: str) -> int:
    """Return the ring position of ``label`` as an unsigned 64-bit integer."""
    if not isinstance(label, str):
        raise HashRingError(f"label must be a string, got {type(label).__name__}")
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[: RING_BITS // 8], "big")


@dataclass(frozen=True, order=True)
class VirtualNode:
    """One replica of a node on the ring; orders by position, then node, then replica."""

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
    total_keys: int

    @property
    def moved_keys(self) -> int:
        return len(self.moves)

    @property
    def moved_fraction(self) -> float:
        """Share of keys that moved; ``0.0`` when there are no keys."""
        return self.moved_keys / self.total_keys if self.total_keys else 0.0


def _validate_nodes(nodes: Iterable[str]) -> tuple[str, ...]:
    if isinstance(nodes, (str, bytes)) or not isinstance(nodes, Iterable):
        raise HashRingError("nodes must be an iterable of strings")
    seen: set[str] = set()
    for node in nodes:
        if not isinstance(node, str):
            raise HashRingError(f"node must be a string, got {type(node).__name__}")
        if not node.strip() or node != node.strip():
            raise HashRingError(f"node name must be non-blank without surrounding whitespace: {node!r}")
        if node in seen:
            raise HashRingError(f"duplicate node: {node!r}")
        seen.add(node)
    if not seen:
        raise HashRingError("ring needs at least one node")
    return tuple(sorted(seen))


def _validate_replicas(replicas: int) -> int:
    if isinstance(replicas, bool) or not isinstance(replicas, int):
        raise HashRingError(f"replicas must be an integer, got {type(replicas).__name__}")
    if not 1 <= replicas <= MAX_REPLICAS:
        raise HashRingError(f"replicas must be between 1 and {MAX_REPLICAS}, got {replicas}")
    return replicas


def _validate_keys(keys: Iterable[str]) -> tuple[str, ...]:
    if isinstance(keys, (str, bytes)) or not isinstance(keys, Iterable):
        raise HashRingError("keys must be an iterable of strings")
    seen: set[str] = set()
    for key in keys:
        if not isinstance(key, str):
            raise HashRingError(f"key must be a string, got {type(key).__name__}")
        if key in seen:
            raise HashRingError(f"duplicate key: {key!r}")
        seen.add(key)
    return tuple(sorted(seen))


@dataclass(frozen=True)
class HashRing:
    """Immutable ring; ``nodes`` are stored sorted so input order never matters."""

    nodes: tuple[str, ...]
    replicas: int = DEFAULT_REPLICAS
    vnodes: tuple[VirtualNode, ...] = field(init=False, repr=False)
    _positions: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        nodes = _validate_nodes(self.nodes)
        replicas = _validate_replicas(self.replicas)
        vnodes = tuple(
            sorted(
                VirtualNode(ring_position(f"{node}#{replica}"), node, replica)
                for node in nodes
                for replica in range(replicas)
            )
        )
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "vnodes", vnodes)
        object.__setattr__(self, "_positions", tuple(vnode.position for vnode in vnodes))

    def locate(self, key: str) -> str:
        """Return the node owning ``key``."""
        if not isinstance(key, str):
            raise HashRingError(f"key must be a string, got {type(key).__name__}")
        index = bisect_left(self._positions, ring_position(key))
        return self.vnodes[index % len(self.vnodes)].node


def build_ring(nodes: Iterable[str], replicas: int = DEFAULT_REPLICAS) -> HashRing:
    """Build a ring from ``nodes`` with ``replicas`` virtual nodes each."""
    return HashRing(nodes=_validate_nodes(nodes), replicas=replicas)


def place_keys(ring: HashRing, keys: Iterable[str]) -> dict[str, str]:
    """Map each key to its owning node, in sorted key order."""
    if not isinstance(ring, HashRing):
        raise HashRingError("ring must be a HashRing")
    return {key: ring.locate(key) for key in _validate_keys(keys)}


def node_loads(ring: HashRing, keys: Iterable[str]) -> dict[str, int]:
    """Count keys per node, including nodes that own none, in sorted node order."""
    placement = place_keys(ring, keys)
    loads = dict.fromkeys(ring.nodes, 0)
    for node in placement.values():
        loads[node] += 1
    return loads


def rebalance_diff(before: HashRing, after: HashRing, keys: Iterable[str]) -> RebalanceDiff:
    """Report which ``keys`` change owner when moving from ``before`` to ``after``."""
    if not isinstance(before, HashRing) or not isinstance(after, HashRing):
        raise HashRingError("before and after must be HashRing instances")
    ordered = _validate_keys(keys)
    moves = []
    for key in ordered:
        source, target = before.locate(key), after.locate(key)
        if source != target:
            moves.append(KeyMove(key, source, target))
    return RebalanceDiff(moves=tuple(moves), total_keys=len(ordered))
