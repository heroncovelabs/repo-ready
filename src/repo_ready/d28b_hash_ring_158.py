"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-158).

``build_ring`` places ``vnodes`` virtual points per node on a 64-bit ring.
Each point is the first eight bytes of the SHA-256 digest of ``"<node>#<i>"``,
so placement is stable across processes and Python versions (unlike the
built-in ``hash``).  ``HashRing.locate`` maps a key to the node owning the
first point clockwise from the key's own hash, wrapping past the top of the
ring.  Points that collide are ordered by node name, so the input order of
nodes never affects the result.

``rebalance_diff`` reports which keys change owner between two rings, sorted
by key.  Malformed input raises ``HashRingError``.
"""

from __future__ import annotations

import bisect
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_VNODES = 100
MAX_VNODES = 10_000


class HashRingError(ValueError):
    """Raised for malformed nodes, keys or virtual-node counts."""


@dataclass(frozen=True)
class Move:
    """One key whose owner differs between the old and the new ring."""

    key: str
    source: str
    target: str


@dataclass(frozen=True)
class HashRing:
    """An immutable ring; ``points`` are ``(position, node)`` pairs in ring order."""

    nodes: tuple[str, ...]
    vnodes: int
    points: tuple[tuple[int, str], ...]

    def locate(self, key: str) -> str:
        """Return the node responsible for ``key``."""
        _check_key(key)
        if not self.points:
            raise HashRingError("cannot locate a key on an empty ring")
        index = bisect.bisect_left(self.points, _hash(key), key=lambda point: point[0])
        return self.points[index % len(self.points)][1]


def _hash(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")


def _check_key(key: object) -> None:
    if not isinstance(key, str):
        raise HashRingError(f"key must be a str, got {type(key).__name__}")


def build_ring(nodes: Iterable[str], vnodes: int = DEFAULT_VNODES) -> HashRing:
    """Build a ring holding ``vnodes`` points for each distinct, non-empty node name."""
    if isinstance(vnodes, bool) or not isinstance(vnodes, int):
        raise HashRingError(f"vnodes must be an int, got {type(vnodes).__name__}")
    if not 1 <= vnodes <= MAX_VNODES:
        raise HashRingError(f"vnodes must be between 1 and {MAX_VNODES}, got {vnodes}")
    if isinstance(nodes, str):
        raise HashRingError("nodes must be an iterable of names, not a single str")

    names = list(nodes)
    for name in names:
        if not isinstance(name, str):
            raise HashRingError(f"node name must be a str, got {type(name).__name__}")
        if not name.strip():
            raise HashRingError("node name must not be empty or blank")
    if len(set(names)) != len(names):
        raise HashRingError("node names must be unique")

    ordered = tuple(sorted(names))
    points = sorted((_hash(f"{name}#{i}"), name) for name in ordered for i in range(vnodes))
    return HashRing(nodes=ordered, vnodes=vnodes, points=tuple(points))


def rebalance_diff(old: HashRing, new: HashRing, keys: Iterable[str]) -> tuple[Move, ...]:
    """Return the moves needed to go from ``old`` to ``new`` for ``keys``, sorted by key.

    Duplicate keys are reported once; keys whose owner is unchanged are omitted.
    """
    if not isinstance(old, HashRing) or not isinstance(new, HashRing):
        raise HashRingError("old and new must both be HashRing instances")
    if isinstance(keys, str):
        raise HashRingError("keys must be an iterable of str, not a single str")

    key_list = list(keys)
    for key in key_list:
        _check_key(key)

    moves = []
    for key in sorted(set(key_list)):
        source, target = old.locate(key), new.locate(key)
        if source != target:
            moves.append(Move(key, source, target))
    return tuple(moves)
