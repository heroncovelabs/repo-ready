"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-108).

:func:`build_ring` places every :class:`Node` on a 64-bit ring
``weight * vnodes`` times.  Each virtual node sits at the first eight bytes
(big-endian) of the SHA-256 digest of ``"<name>#<replica>"``, so placement
depends only on the inputs and never on process state such as
``PYTHONHASHSEED``.  Points are ordered by ``(position, node, replica)``,
which keeps lookups deterministic even if two virtual nodes collide.

A key belongs to the first virtual node at or clockwise after the key's own
hash, wrapping past the top of the ring.  :func:`rebalance_diff` compares two
rings over a set of keys and reports every key whose owner changes.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass, field

RING_SIZE = 2**64
DEFAULT_VNODES = 64
MAX_VNODES = 4096
MAX_WEIGHT = 1024


class HashRingError(ValueError):
    """Raised for malformed nodes, keys, or ring parameters."""


def _check_int(name: str, value: object, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HashRingError(f"{name} must be an int, got {type(value).__name__}")
    if not low <= value <= high:
        raise HashRingError(f"{name} must be between {low} and {high}, got {value}")
    return value


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise HashRingError(f"key must be a str, got {type(key).__name__}")
    return key


def hash_position(value: str) -> int:
    """Return the ring position (``0 <= p < RING_SIZE``) of ``value``."""
    if not isinstance(value, str):
        raise HashRingError(f"value must be a str, got {type(value).__name__}")
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass(frozen=True)
class Node:
    """A physical node; ``weight`` scales its number of virtual nodes."""

    name: str
    weight: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise HashRingError("node name must be a non-empty string")
        if self.name != self.name.strip():
            raise HashRingError(f"node name must not have surrounding whitespace: {self.name!r}")
        _check_int("weight", self.weight, 1, MAX_WEIGHT)


@dataclass(frozen=True, order=True)
class RingPoint:
    """One virtual node: replica ``replica`` of ``node`` at ``position``."""

    position: int
    node: str
    replica: int


@dataclass(frozen=True)
class Move:
    """A key whose owner changes from ``source`` to ``target``."""

    key: str
    source: str
    target: str


@dataclass(frozen=True)
class HashRing:
    """An immutable ring; build it with :func:`build_ring`."""

    nodes: tuple[Node, ...]
    vnodes: int
    points: tuple[RingPoint, ...] = field(repr=False)
    _positions: tuple[int, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.points:
            raise HashRingError("ring needs at least one point")
        object.__setattr__(self, "_positions", tuple(point.position for point in self.points))

    @property
    def node_names(self) -> tuple[str, ...]:
        """Node names in sorted order."""
        return tuple(node.name for node in self.nodes)

    def locate(self, key: str) -> str:
        """Return the name of the node that owns ``key``."""
        index = bisect_left(self._positions, hash_position(_check_key(key)))
        return self.points[index % len(self.points)].node

    def assign(self, keys: Iterable[str]) -> dict[str, str]:
        """Map each distinct key to its owner, ordered by key."""
        return {key: self.locate(key) for key in sorted({_check_key(key) for key in keys})}


def build_ring(nodes: Iterable[Node | str], vnodes: int = DEFAULT_VNODES) -> HashRing:
    """Build a ring from ``nodes`` (``Node`` or bare names, weight 1).

    Raises :class:`HashRingError` for an empty or duplicated node set, a
    malformed node, or ``vnodes`` outside ``1..MAX_VNODES``.
    """
    _check_int("vnodes", vnodes, 1, MAX_VNODES)
    if isinstance(nodes, (str, Node)):
        raise HashRingError("nodes must be an iterable of nodes, not a single node")
    normalized: dict[str, Node] = {}
    for item in nodes:
        node = Node(item) if isinstance(item, str) else item
        if not isinstance(node, Node):
            raise HashRingError(f"node must be a Node or str, got {type(item).__name__}")
        if node.name in normalized:
            raise HashRingError(f"duplicate node name: {node.name!r}")
        normalized[node.name] = node
    if not normalized:
        raise HashRingError("ring needs at least one node")

    ordered = tuple(normalized[name] for name in sorted(normalized))
    points = sorted(
        RingPoint(hash_position(f"{node.name}#{replica}"), node.name, replica)
        for node in ordered
        for replica in range(node.weight * vnodes)
    )
    return HashRing(nodes=ordered, vnodes=vnodes, points=tuple(points))


def rebalance_diff(before: HashRing, after: HashRing, keys: Iterable[str]) -> tuple[Move, ...]:
    """Return the keys whose owner differs between ``before`` and ``after``.

    Moves are ordered by key; duplicate keys are reported once.
    """
    for name, ring in (("before", before), ("after", after)):
        if not isinstance(ring, HashRing):
            raise HashRingError(f"{name} must be a HashRing, got {type(ring).__name__}")
    old = before.assign(keys)
    return tuple(
        Move(key, source, target)
        for key, source in old.items()
        if (target := after.locate(key)) != source
    )
