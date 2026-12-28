"""Deterministic consistent-hashing ring placement with virtual nodes.

``build_ring`` places ``vnodes`` virtual points per node on a 64-bit ring,
each at the first eight bytes (big-endian) of ``sha256("<node>#<replica>")``.
A key belongs to the first point clockwise from its own hash, wrapping around
to the lowest point.  Points are ordered by ``(position, node, replica)``, so a
hash collision is resolved the same way regardless of input order.

``assign`` places a batch of keys and ``rebalance`` reports which keys move
when the ring changes from one node set to another.  All results are sorted,
so identical inputs always produce identical outputs.  Malformed input raises
``HashRingError``.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_VNODES = 64
MAX_VNODES = 4096
RING_SIZE = 1 << 64


class HashRingError(ValueError):
    """Raised when ring nodes, virtual node counts, or keys are malformed."""


@dataclass(frozen=True)
class RingPoint:
    """One virtual node: ``replica`` of ``node`` placed at ``position``."""

    position: int
    node: str
    replica: int


@dataclass(frozen=True)
class HashRing:
    """An immutable ring; ``nodes`` is sorted and ``points`` ordered by position."""

    nodes: tuple[str, ...]
    vnodes: int
    points: tuple[RingPoint, ...]


@dataclass(frozen=True)
class Placement:
    """The node that owns ``key``."""

    key: str
    node: str


@dataclass(frozen=True)
class Move:
    """A key whose owner changes from ``source`` to ``target``."""

    key: str
    source: str
    target: str


@dataclass(frozen=True)
class RebalanceDiff:
    """Keys that change owner between two rings, sorted by key."""

    moves: tuple[Move, ...]
    unchanged: int

    @property
    def total(self) -> int:
        return len(self.moves) + self.unchanged

    @property
    def moved_fraction(self) -> float:
        return len(self.moves) / self.total if self.total else 0.0


def hash_position(value: str) -> int:
    """Return the ring position of ``value`` in ``[0, RING_SIZE)``."""
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def build_ring(nodes: Iterable[str], vnodes: int = DEFAULT_VNODES) -> HashRing:
    """Build a ring with ``vnodes`` virtual points for each distinct node name."""
    if isinstance(vnodes, bool) or not isinstance(vnodes, int):
        raise HashRingError("vnodes must be an integer")
    if not 1 <= vnodes <= MAX_VNODES:
        raise HashRingError(f"vnodes must be between 1 and {MAX_VNODES}")
    names = _as_list(nodes, "nodes")
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise HashRingError("each node must be a non-empty string")
    if len(set(names)) != len(names):
        raise HashRingError("nodes must not contain duplicates")
    points = sorted(
        (
            RingPoint(hash_position(f"{node}#{replica}"), node, replica)
            for node in names
            for replica in range(vnodes)
        ),
        key=lambda point: (point.position, point.node, point.replica),
    )
    return HashRing(tuple(sorted(names)), vnodes, tuple(points))


def locate(ring: HashRing, key: str) -> str:
    """Return the node owning ``key``."""
    _validate_key(key)
    return _owner(ring, key)


def assign(ring: HashRing, keys: Iterable[str]) -> tuple[Placement, ...]:
    """Place every distinct key on ``ring``, sorted by key."""
    return tuple(Placement(key, _owner(ring, key)) for key in _distinct_keys(keys))


def rebalance(old: HashRing, new: HashRing, keys: Iterable[str]) -> RebalanceDiff:
    """Report which distinct keys change owner when ``old`` is replaced by ``new``."""
    moves = []
    unchanged = 0
    for key in _distinct_keys(keys):
        source, target = _owner(old, key), _owner(new, key)
        if source == target:
            unchanged += 1
        else:
            moves.append(Move(key, source, target))
    return RebalanceDiff(tuple(moves), unchanged)


def _owner(ring: HashRing, key: str) -> str:
    if not ring.points:
        raise HashRingError("ring has no nodes")
    index = bisect_left(ring.points, hash_position(key), key=lambda point: point.position)
    return ring.points[index % len(ring.points)].node


def _distinct_keys(keys: Iterable[str]) -> list[str]:
    items = _as_list(keys, "keys")
    for key in items:
        _validate_key(key)
    return sorted(set(items))


def _as_list(values: Iterable[str], label: str) -> list[str]:
    if isinstance(values, (str, bytes)):
        raise HashRingError(f"{label} must be an iterable of strings, not a single value")
    try:
        return list(values)
    except TypeError:
        raise HashRingError(f"{label} must be an iterable of strings") from None


def _validate_key(key: object) -> None:
    if not isinstance(key, str):
        raise HashRingError("each key must be a string")
