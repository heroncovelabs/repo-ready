"""Deterministic consistent hash ring with virtual nodes.

Each node owns ``virtual_nodes`` points on a ring, located at the SHA-256 of
``"<node>#<index>"``. A key belongs to the node owning the first point at or
after the SHA-256 of the key, wrapping around to the first point. Adding a node
therefore only moves keys to that node, and removing a node only moves the keys
it owned. Placement never depends on insertion order, process or platform.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable

DEFAULT_VIRTUAL_NODES = 100


class EmptyRingError(LookupError):
    """A key was routed on a ring that has no nodes."""


def hash_key(key: str) -> int:
    """Return the ring position of ``key``: its SHA-256 digest as an integer.

    Raises ``TypeError`` when ``key`` is not a string and ``ValueError`` when it
    cannot be encoded as UTF-8.
    """
    if not isinstance(key, str):
        raise TypeError(f"key must be a string, got {type(key).__name__}")
    try:
        data = key.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"key is not encodable as UTF-8: {key!r}") from None
    return int.from_bytes(hashlib.sha256(data).digest(), "big")


def _check_node(node: str) -> None:
    if not isinstance(node, str):
        raise TypeError(f"node must be a string, got {type(node).__name__}")
    if not node:
        raise ValueError("node must not be empty")


class ConsistentHashRing:
    """Route string keys to named nodes with minimal movement on membership changes."""

    def __init__(
        self, nodes: Iterable[str] = (), virtual_nodes: int = DEFAULT_VIRTUAL_NODES
    ) -> None:
        """Build a ring holding ``nodes``, each with ``virtual_nodes`` points.

        Raises ``TypeError`` for a non-integer ``virtual_nodes``, a single string
        passed as ``nodes`` or a non-string node, and ``ValueError`` for
        ``virtual_nodes`` below 1 or an empty or duplicate node.
        """
        if isinstance(virtual_nodes, bool) or not isinstance(virtual_nodes, int):
            raise TypeError(f"virtual_nodes must be an integer, got {type(virtual_nodes).__name__}")
        if virtual_nodes < 1:
            raise ValueError(f"virtual_nodes must be at least 1, got {virtual_nodes}")
        if isinstance(nodes, (str, bytes)):
            raise TypeError("nodes must be an iterable of strings, not a single string")
        self._virtual_nodes = virtual_nodes
        self._nodes: set[str] = set()
        # Sorted (position, node) pairs; equal positions are ordered by node name.
        self._points: list[tuple[int, str]] = []
        for node in nodes:
            self.add_node(node)

    @property
    def virtual_nodes(self) -> int:
        """Number of ring points per node."""
        return self._virtual_nodes

    @property
    def nodes(self) -> tuple[str, ...]:
        """The nodes on the ring, sorted by name."""
        return tuple(sorted(self._nodes))

    def add_node(self, node: str) -> None:
        """Add ``node``; raise ``ValueError`` if it is empty or already present."""
        _check_node(node)
        if node in self._nodes:
            raise ValueError(f"node already on the ring: {node!r}")
        # All points are computed before any state changes.
        points = [(hash_key(f"{node}#{index}"), node) for index in range(self._virtual_nodes)]
        self._points = sorted(self._points + points)
        self._nodes.add(node)

    def remove_node(self, node: str) -> None:
        """Remove ``node``; raise ``ValueError`` if it is empty or not present."""
        _check_node(node)
        if node not in self._nodes:
            raise ValueError(f"node not on the ring: {node!r}")
        self._points = [point for point in self._points if point[1] != node]
        self._nodes.remove(node)

    def get_node(self, key: str) -> str:
        """Return the node that owns ``key``.

        Raises ``TypeError`` or ``ValueError`` for an invalid key (see
        ``hash_key``) and ``EmptyRingError`` when the ring has no nodes.
        """
        position = hash_key(key)
        if not self._points:
            raise EmptyRingError("cannot route a key on an empty ring")
        # The 1-tuple sorts before every (position, node) pair at that position.
        index = bisect_left(self._points, (position,))
        return self._points[index % len(self._points)][1]
