"""Deterministic consistent hash ring with configurable virtual nodes.

Each physical node is placed on the ring at ``vnodes`` points.  A point's
position is the first 8 bytes (big-endian) of the SHA-256 digest of
``"<node>#<index>"``; a key's position is the same function of the UTF-8 key.
A key is routed to the owner of the first point at or clockwise after the
key's position, wrapping around at the end of the ring.

Because positions depend only on node names, keys and ``vnodes``, routing is
identical across processes and Python versions (no reliance on ``hash()``).
Adding a node only moves keys onto that node, and removing a node only moves
the keys it owned; every other key keeps its assignment.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable

DEFAULT_VNODES = 100
_POSITION_BYTES = 8


class HashRingError(ValueError):
    """Raised for invalid ring configuration, nodes or lookups."""


class EmptyRingError(HashRingError):
    """Raised when routing a key on a ring with no nodes."""


def ring_position(value: str) -> int:
    """Return the deterministic ring position of ``value`` (64-bit integer)."""
    if not isinstance(value, str):
        raise TypeError(f"value must be a str, got {type(value).__name__}")
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:_POSITION_BYTES], "big")


def _validate_vnodes(vnodes: int) -> int:
    if isinstance(vnodes, bool) or not isinstance(vnodes, int):
        raise TypeError(f"vnodes must be an int, got {type(vnodes).__name__}")
    if vnodes < 1:
        raise HashRingError(f"vnodes must be >= 1, got {vnodes}")
    return vnodes


def _validate_node(node: str) -> str:
    if not isinstance(node, str):
        raise TypeError(f"node must be a str, got {type(node).__name__}")
    if not node.strip():
        raise HashRingError("node must be a non-empty string")
    return node


class ConsistentHashRing:
    """A consistent hash ring mapping string keys to string node names."""

    def __init__(self, nodes: Iterable[str] = (), vnodes: int = DEFAULT_VNODES) -> None:
        self._vnodes = _validate_vnodes(vnodes)
        self._nodes: set[str] = set()
        self._points: list[tuple[int, str]] = []
        self._positions: list[int] = []
        if isinstance(nodes, str):
            raise TypeError("nodes must be an iterable of str, not a single str")
        for node in nodes:
            self.add_node(node)

    @property
    def vnodes(self) -> int:
        """Number of virtual nodes placed on the ring per physical node."""
        return self._vnodes

    @property
    def nodes(self) -> tuple[str, ...]:
        """Physical nodes on the ring, sorted by name."""
        return tuple(sorted(self._nodes))

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, node: object) -> bool:
        return node in self._nodes

    def add_node(self, node: str) -> None:
        """Place ``node`` on the ring; raises if it is already present."""
        _validate_node(node)
        if node in self._nodes:
            raise HashRingError(f"node {node!r} is already on the ring")
        self._nodes.add(node)
        self._points.extend(
            (ring_position(f"{node}#{index}"), node) for index in range(self._vnodes)
        )
        self._rebuild()

    def remove_node(self, node: str) -> None:
        """Remove ``node`` from the ring; raises if it is not present."""
        _validate_node(node)
        if node not in self._nodes:
            raise HashRingError(f"node {node!r} is not on the ring")
        self._nodes.remove(node)
        self._points = [point for point in self._points if point[1] != node]
        self._rebuild()

    def get_node(self, key: str) -> str:
        """Return the node that owns ``key``."""
        return self._points[self._start_index(key)][1]

    def get_nodes(self, key: str, count: int) -> tuple[str, ...]:
        """Return ``count`` distinct nodes for ``key`` in clockwise ring order.

        The first entry always equals :meth:`get_node`; the rest are suitable
        as replicas or fallbacks.
        """
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"count must be an int, got {type(count).__name__}")
        if count < 1:
            raise HashRingError(f"count must be >= 1, got {count}")
        start = self._start_index(key)
        if count > len(self._nodes):
            raise HashRingError(
                f"count {count} exceeds the number of nodes ({len(self._nodes)})"
            )
        selected: list[str] = []
        total = len(self._points)
        for offset in range(total):
            node = self._points[(start + offset) % total][1]
            if node not in selected:
                selected.append(node)
                if len(selected) == count:
                    break
        return tuple(selected)

    def _start_index(self, key: str) -> int:
        if not isinstance(key, str):
            raise TypeError(f"key must be a str, got {type(key).__name__}")
        if not self._points:
            raise EmptyRingError("cannot route a key on an empty ring")
        return bisect_left(self._positions, ring_position(key)) % len(self._points)

    def _rebuild(self) -> None:
        # Sorting by (position, node) breaks position ties deterministically.
        self._points.sort()
        self._positions = [position for position, _ in self._points]
