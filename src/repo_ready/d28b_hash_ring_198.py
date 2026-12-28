"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-198).

Every node contributes ``replicas * weight`` virtual nodes.  A virtual node is
placed at the first 64 bits (big-endian) of the SHA-256 digest of
``"<node_id>#<index>"``; a key is owned by the first virtual node whose
position is greater than or equal to the key's position, wrapping around to
the start of the ring.  Positions that collide are ordered by node id and then
virtual-node index, so placement never depends on input order.

``rebalance_diff`` compares two rings over a set of keys and reports, in sorted
key order, which keys change owner.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

DEFAULT_REPLICAS = 64
MAX_REPLICAS = 1024
MAX_WEIGHT = 100
RING_SIZE = 2**64


class HashRingError(ValueError):
    """Raised when ring inputs are malformed or a lookup is impossible."""


@dataclass(frozen=True, order=True)
class VirtualNode:
    position: int
    node_id: str
    index: int


@dataclass(frozen=True)
class Move:
    key: str
    source: str
    target: str


@dataclass(frozen=True)
class RebalanceDiff:
    moves: tuple[Move, ...]
    unchanged: int

    @property
    def moved(self) -> int:
        return len(self.moves)

    @property
    def total(self) -> int:
        return self.moved + self.unchanged


@dataclass(frozen=True)
class HashRing:
    vnodes: tuple[VirtualNode, ...]
    weights: tuple[tuple[str, int], ...]
    replicas: int

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(node_id for node_id, _ in self.weights)

    def locate(self, key: str) -> str:
        """Return the node id owning ``key``."""
        if not self.vnodes:
            raise HashRingError("cannot locate a key on an empty ring")
        position = hash_position(_check_text(key, "key"))
        index = bisect_left(self.vnodes, position, key=lambda vnode: vnode.position)
        return self.vnodes[index % len(self.vnodes)].node_id


def _check_text(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise HashRingError(f"{label} must be a str, got {type(value).__name__}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise HashRingError(f"{label} must be valid UTF-8 text") from None
    return value


def _check_int(value: object, label: str, low: int, high: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise HashRingError(f"{label} must be an int, got {type(value).__name__}")
    if not low <= value <= high:
        raise HashRingError(f"{label} must be between {low} and {high}, got {value}")
    return value


def hash_position(text: str) -> int:
    """Map ``text`` to a ring position in ``[0, RING_SIZE)``."""
    digest = hashlib.sha256(_check_text(text, "text").encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _normalize_nodes(nodes: Iterable[str] | Mapping[str, int]) -> dict[str, int]:
    if isinstance(nodes, (str, bytes)):
        raise HashRingError("nodes must be a collection of node ids, not a single string")
    if isinstance(nodes, Mapping):
        items = list(nodes.items())
    else:
        try:
            items = [(node_id, 1) for node_id in nodes]
        except TypeError:
            raise HashRingError("nodes must be an iterable of node ids") from None
    weights: dict[str, int] = {}
    for node_id, weight in items:
        _check_text(node_id, "node id")
        if not node_id or node_id != node_id.strip():
            raise HashRingError(f"node id must be non-empty without surrounding whitespace: {node_id!r}")
        if node_id in weights:
            raise HashRingError(f"duplicate node id: {node_id!r}")
        weights[node_id] = _check_int(weight, f"weight for {node_id!r}", 1, MAX_WEIGHT)
    return weights


def build_ring(
    nodes: Iterable[str] | Mapping[str, int],
    *,
    replicas: int = DEFAULT_REPLICAS,
) -> HashRing:
    """Build a ring from node ids or a ``{node_id: weight}`` mapping.

    An empty collection yields an empty ring, which can be built and diffed
    against but cannot locate keys.
    """
    _check_int(replicas, "replicas", 1, MAX_REPLICAS)
    weights = _normalize_nodes(nodes)
    vnodes = sorted(
        VirtualNode(hash_position(f"{node_id}#{index}"), node_id, index)
        for node_id, weight in weights.items()
        for index in range(replicas * weight)
    )
    return HashRing(tuple(vnodes), tuple(sorted(weights.items())), replicas)


def _check_keys(keys: Iterable[str]) -> list[str]:
    if isinstance(keys, (str, bytes)):
        raise HashRingError("keys must be a collection of keys, not a single string")
    try:
        return sorted({_check_text(key, "key") for key in keys})
    except TypeError:
        raise HashRingError("keys must be an iterable of str") from None


def place_keys(ring: HashRing, keys: Iterable[str]) -> dict[str, str]:
    """Return ``{key: node_id}`` for the unique ``keys`` in sorted key order."""
    return {key: ring.locate(key) for key in _check_keys(keys)}


def rebalance_diff(before: HashRing, after: HashRing, keys: Iterable[str]) -> RebalanceDiff:
    """Report which of ``keys`` change owner when moving from ``before`` to ``after``."""
    unique_keys = _check_keys(keys)
    moves = []
    for key in unique_keys:
        source, target = before.locate(key), after.locate(key)
        if source != target:
            moves.append(Move(key, source, target))
    return RebalanceDiff(tuple(moves), len(unique_keys) - len(moves))
