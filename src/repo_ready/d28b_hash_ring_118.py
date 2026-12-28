"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-118).

``build_ring`` places ``vnodes`` virtual points per node on a 64-bit ring.  A
point's position is the first eight bytes (big-endian) of the SHA-256 digest of
``"<node>#<replica>"``, so placement is identical across processes, platforms
and Python hash seeds.  Points are ordered by ``(position, node, replica)``,
which also breaks the (astronomically unlikely) tie of two equal positions.

``HashRing.locate`` maps a key to the first point clockwise from the key's
hash, wrapping past the end of the ring.  ``rebalance_diff`` compares the
placement of a set of keys on two rings and lists every key that moves.

Malformed inputs raise ``HashRingError`` (a ``ValueError``).
"""

from __future__ import annotations

import bisect
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

RING_SIZE = 1 << 64
DEFAULT_VNODES = 100
MAX_VNODES = 10_000


class HashRingError(ValueError):
    """Raised when ring nodes, keys or parameters are malformed."""


def hash_key(value: str) -> int:
    """Return the ring position of ``value`` in ``[0, RING_SIZE)``."""
    if not isinstance(value, str):
        raise HashRingError(f"value must be a str, got {type(value).__name__}")
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass(frozen=True)
class RingPoint:
    """One virtual node: ``replica`` of ``node`` placed at ``position``."""

    position: int
    node: str
    replica: int


@dataclass(frozen=True)
class HashRing:
    """An immutable ring; build instances with ``build_ring``."""

    nodes: tuple[str, ...]
    vnodes: int
    points: tuple[RingPoint, ...]

    def locate(self, key: str) -> str:
        """Return the node owning ``key``."""
        position = hash_key(key)
        if not self.points:
            raise HashRingError("cannot locate a key on an empty ring")
        index = bisect.bisect_left(self.points, position, key=lambda point: point.position)
        return self.points[index % len(self.points)].node

    def place(self, keys: Iterable[str]) -> dict[str, str]:
        """Map each distinct key to its node, in sorted key order."""
        return {key: self.locate(key) for key in _validate_keys(keys)}


@dataclass(frozen=True)
class KeyMove:
    """A key whose owner changes from ``source`` to ``target``."""

    key: str
    source: str
    target: str


@dataclass(frozen=True)
class RebalanceDiff:
    """Key movements between two rings, sorted by key."""

    moves: tuple[KeyMove, ...]
    unchanged: int

    @property
    def moved(self) -> int:
        return len(self.moves)


def build_ring(nodes: Iterable[str], vnodes: int = DEFAULT_VNODES) -> HashRing:
    """Build a ring with ``vnodes`` virtual points for each node.

    ``nodes`` must be distinct non-empty strings; an empty collection yields an
    empty ring.  The ring's ``nodes`` are stored sorted so input order never
    affects equality or placement.
    """
    if isinstance(vnodes, bool) or not isinstance(vnodes, int):
        raise HashRingError(f"vnodes must be an int, got {type(vnodes).__name__}")
    if not 1 <= vnodes <= MAX_VNODES:
        raise HashRingError(f"vnodes must be between 1 and {MAX_VNODES}, got {vnodes}")
    if isinstance(nodes, (str, bytes)):
        raise HashRingError("nodes must be a collection of str, not a single string")
    seen: set[str] = set()
    for node in nodes:
        if not isinstance(node, str):
            raise HashRingError(f"node must be a str, got {type(node).__name__}")
        if not node.strip():
            raise HashRingError("node must be a non-empty string")
        if node in seen:
            raise HashRingError(f"duplicate node: {node!r}")
        seen.add(node)
    ordered = tuple(sorted(seen))
    points = sorted(
        (
            RingPoint(hash_key(f"{node}#{replica}"), node, replica)
            for node in ordered
            for replica in range(vnodes)
        ),
        key=lambda point: (point.position, point.node, point.replica),
    )
    return HashRing(ordered, vnodes, tuple(points))


def rebalance_diff(old: HashRing, new: HashRing, keys: Iterable[str]) -> RebalanceDiff:
    """Report which of ``keys`` change owner when moving from ``old`` to ``new``."""
    for name, ring in (("old", old), ("new", new)):
        if not isinstance(ring, HashRing):
            raise HashRingError(f"{name} must be a HashRing, got {type(ring).__name__}")
    moves: list[KeyMove] = []
    unchanged = 0
    for key in _validate_keys(keys):
        source, target = old.locate(key), new.locate(key)
        if source == target:
            unchanged += 1
        else:
            moves.append(KeyMove(key, source, target))
    return RebalanceDiff(tuple(moves), unchanged)


def _validate_keys(keys: Iterable[str]) -> list[str]:
    if isinstance(keys, (str, bytes)):
        raise HashRingError("keys must be a collection of str, not a single string")
    validated = list(keys)
    for key in validated:
        if not isinstance(key, str):
            raise HashRingError(f"key must be a str, got {type(key).__name__}")
    return sorted(set(validated))
