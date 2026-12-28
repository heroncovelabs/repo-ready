"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-048).

A :class:`HashRing` places ``replicas`` virtual points per node on a 64-bit
ring.  Each point's position is the first eight bytes (big-endian) of the
SHA-256 digest of ``"<node>#<index>"``, so placement is identical across
processes and Python versions (no reliance on :func:`hash`).  A key belongs to
the first point at or after its own hash, wrapping past the end of the ring;
points sharing a position are ordered by node name.

:func:`assign` maps keys to nodes and :func:`rebalance_diff` lists the keys
whose owner changes between two rings, sorted by key.  Malformed input raises
:class:`HashRingError`.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass, field

DEFAULT_REPLICAS = 100
MAX_REPLICAS = 10_000
RING_SIZE = 2**64


class HashRingError(ValueError):
    """Raised for malformed nodes, keys, replica counts or an empty ring."""


def hash_key(value: str) -> int:
    """Return the ring position of ``value`` in ``[0, RING_SIZE)``."""
    if not isinstance(value, str):
        raise HashRingError(f"value must be a string, got {type(value).__name__}")
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _validate_nodes(nodes: Iterable[str]) -> tuple[str, ...]:
    if isinstance(nodes, (str, bytes)) or not isinstance(nodes, Iterable):
        raise HashRingError("nodes must be an iterable of strings")
    seen: set[str] = set()
    for node in nodes:
        if not isinstance(node, str) or not node.strip():
            raise HashRingError(f"node names must be non-empty strings, got {node!r}")
        if node in seen:
            raise HashRingError(f"duplicate node {node!r}")
        seen.add(node)
    return tuple(sorted(seen))


def _validate_keys(keys: Iterable[str]) -> tuple[str, ...]:
    if isinstance(keys, (str, bytes)) or not isinstance(keys, Iterable):
        raise HashRingError("keys must be an iterable of strings")
    keys = tuple(keys)
    for key in keys:
        if not isinstance(key, str):
            raise HashRingError(f"keys must be strings, got {type(key).__name__}")
    return tuple(sorted(set(keys)))


@dataclass(frozen=True)
class HashRing:
    """A consistent-hashing ring over ``nodes`` with ``replicas`` points each.

    ``nodes`` is normalized to a sorted tuple, so rings built from the same
    nodes in any order compare equal.  An empty ring is allowed but cannot
    locate keys.
    """

    nodes: tuple[str, ...] = ()
    replicas: int = DEFAULT_REPLICAS
    _points: tuple[tuple[int, str], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.replicas, bool) or not isinstance(self.replicas, int):
            raise HashRingError("replicas must be an integer")
        if not 1 <= self.replicas <= MAX_REPLICAS:
            raise HashRingError(f"replicas must be between 1 and {MAX_REPLICAS}, got {self.replicas}")
        nodes = _validate_nodes(self.nodes)
        points = sorted(
            (hash_key(f"{node}#{index}"), node) for node in nodes for index in range(self.replicas)
        )
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "_points", tuple(points))

    @property
    def points(self) -> tuple[tuple[int, str], ...]:
        """All virtual points as ``(position, node)`` sorted by position, then node."""
        return self._points

    def locate(self, key: str) -> str:
        """Return the node owning ``key``."""
        position = hash_key(key)
        if not self._points:
            raise HashRingError("cannot locate a key on an empty ring")
        index = bisect_left(self._points, (position, ""))
        return self._points[index % len(self._points)][1]


@dataclass(frozen=True)
class Move:
    """A key whose owner changes from ``source`` to ``target``."""

    key: str
    source: str
    target: str


def assign(ring: HashRing, keys: Iterable[str]) -> dict[str, str]:
    """Map each distinct key to its node, in sorted key order."""
    if not isinstance(ring, HashRing):
        raise HashRingError("ring must be a HashRing")
    return {key: ring.locate(key) for key in _validate_keys(keys)}


def rebalance_diff(old: HashRing, new: HashRing, keys: Iterable[str]) -> tuple[Move, ...]:
    """Return the keys that change owner going from ``old`` to ``new``, sorted by key."""
    keys = _validate_keys(keys)
    before = assign(old, keys)
    after = assign(new, keys)
    return tuple(Move(key, before[key], after[key]) for key in keys if before[key] != after[key])
