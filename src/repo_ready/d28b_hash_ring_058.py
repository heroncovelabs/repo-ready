"""Deterministic consistent-hashing ring with virtual nodes and rebalance diffs.

``HashRing`` places string keys on a 64-bit ring.  Every physical node owns
``replicas`` virtual points whose positions are derived from SHA-256 digests of
``"<node>#<index>"``, so the same nodes always produce the same placement on any
machine and Python version.  A key belongs to the first ring point clockwise from
its own hash (wrapping around to the first point).

``compute_rebalance`` compares the placement of a set of keys before and after a
ring change and reports which keys move, and from where to where, sorted by key.

All public inputs are validated: non-string names raise ``TypeError``; empty,
whitespace-only, unencodable, duplicate, unknown or otherwise invalid values raise
``HashRingError`` (a ``ValueError`` subclass).
"""

from __future__ import annotations

import bisect
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_REPLICAS = 100


class HashRingError(ValueError):
    """Raised when a ring operation receives invalid or inconsistent input."""


@dataclass(frozen=True)
class KeyMove:
    """A key whose owning node changes between two rings."""

    key: str
    source: str
    target: str


@dataclass(frozen=True)
class RebalanceDiff:
    """Result of comparing key placement before and after a ring change.

    ``moves`` is sorted by key; ``unchanged`` counts keys that keep their node.
    """

    moves: tuple[KeyMove, ...]
    unchanged: int

    @property
    def total(self) -> int:
        return len(self.moves) + self.unchanged


def hash_position(text: str) -> int:
    """Return the 64-bit ring position of ``text`` (SHA-256, first 8 bytes)."""
    _validate_name(text, "text")
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def _validate_name(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, not {type(value).__name__}")
    if not value.strip():
        raise HashRingError(f"{label} must be a non-empty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise HashRingError(f"{label} must be valid UTF-8 text") from exc
    return value


def _validate_replicas(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"replicas must be an int, not {type(value).__name__}")
    if value < 1:
        raise HashRingError(f"replicas must be at least 1, got {value}")
    return value


class HashRing:
    """Consistent-hash ring with ``replicas`` virtual nodes per physical node."""

    def __init__(self, nodes: Iterable[str] = (), *, replicas: int = DEFAULT_REPLICAS) -> None:
        if isinstance(nodes, str):
            raise TypeError("nodes must be an iterable of str, not a single str")
        self._replicas = _validate_replicas(replicas)
        self._nodes: list[str] = []
        self._points: list[tuple[int, str]] = []
        self._hashes: list[int] = []
        for node in nodes:
            self.add_node(node)

    @property
    def replicas(self) -> int:
        return self._replicas

    @property
    def nodes(self) -> tuple[str, ...]:
        """Physical node names in sorted order."""
        return tuple(self._nodes)

    def __len__(self) -> int:
        return len(self._nodes)

    def add_node(self, node: str) -> None:
        """Add a physical node; raises ``HashRingError`` if it is already present."""
        _validate_name(node, "node")
        if node in self._nodes:
            raise HashRingError(f"node already in ring: {node!r}")
        new_points = [
            (hash_position(f"{node}#{index}"), node) for index in range(self._replicas)
        ]
        self._nodes = sorted([*self._nodes, node])
        self._points = sorted([*self._points, *new_points])
        self._hashes = [position for position, _ in self._points]

    def remove_node(self, node: str) -> None:
        """Remove a physical node; raises ``HashRingError`` if it is not present."""
        _validate_name(node, "node")
        if node not in self._nodes:
            raise HashRingError(f"node not in ring: {node!r}")
        self._nodes.remove(node)
        self._points = [point for point in self._points if point[1] != node]
        self._hashes = [position for position, _ in self._points]

    def get_node(self, key: str) -> str:
        """Return the node owning ``key``; raises ``HashRingError`` on an empty ring."""
        _validate_name(key, "key")
        if not self._points:
            raise HashRingError("cannot place a key on an empty ring")
        index = bisect.bisect_left(self._hashes, hash_position(key))
        if index == len(self._points):
            index = 0
        return self._points[index][1]


def compute_rebalance(
    keys: Iterable[str], before: HashRing, after: HashRing
) -> RebalanceDiff:
    """Report which of ``keys`` change owner between ``before`` and ``after``.

    Duplicate keys are counted once.  Keys are processed in sorted order so the
    result is deterministic.  An empty key set yields an empty diff; otherwise an
    empty ring on either side raises ``HashRingError``.
    """
    if isinstance(keys, str):
        raise TypeError("keys must be an iterable of str, not a single str")
    if not isinstance(before, HashRing) or not isinstance(after, HashRing):
        raise TypeError("before and after must be HashRing instances")
    unique_keys = sorted({_validate_name(key, "key") for key in keys})
    moves: list[KeyMove] = []
    unchanged = 0
    for key in unique_keys:
        source = before.get_node(key)
        target = after.get_node(key)
        if source == target:
            unchanged += 1
        else:
            moves.append(KeyMove(key=key, source=source, target=target))
    return RebalanceDiff(moves=tuple(moves), unchanged=unchanged)
