"""Deterministic consistent hash ring with virtual nodes, built on SHA-256.

A :class:`ConsistentHashRing` routes keys to named nodes.  Every node owns
``virtual_nodes`` points on a ring of 256-bit SHA-256 digests; the point for
replica ``index`` of ``node`` is ``SHA-256("<index>:<node>")`` over UTF-8.  A
key belongs to the node owning the first point at or after ``SHA-256(key)``,
wrapping around to the lowest point.

Placement depends only on the set of nodes, ``virtual_nodes`` and the key, so
it is identical across processes, platforms and insertion orders.  Key
movement is minimal: adding a node only moves keys *to* that node, and
removing a node only moves the keys that node owned.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterable
from hashlib import sha256

DEFAULT_VIRTUAL_NODES = 160


class HashRingError(ValueError):
    """Raised for invalid arguments or lookups on an empty ring."""


class ConsistentHashRing:
    """Route ``str`` or ``bytes`` keys to nodes identified by strings.

    A ``str`` key is routed as its UTF-8 bytes, so ``"a"`` and ``b"a"`` reach
    the same node.  Node names are non-empty strings compared exactly.
    """

    def __init__(
        self,
        nodes: Iterable[str] = (),
        *,
        virtual_nodes: int = DEFAULT_VIRTUAL_NODES,
    ) -> None:
        if (
            not isinstance(virtual_nodes, int)
            or isinstance(virtual_nodes, bool)
            or virtual_nodes < 1
        ):
            raise HashRingError("virtual_nodes must be a positive integer")
        if isinstance(nodes, (str, bytes)):
            raise HashRingError("nodes must be an iterable of node names")
        self._virtual_nodes = virtual_nodes
        self._nodes: set[str] = set()
        # Sorted (digest, node) pairs; the node name breaks digest ties.
        self._points: list[tuple[bytes, str]] = []
        for node in nodes:
            self.add_node(node)

    @property
    def virtual_nodes(self) -> int:
        """Number of ring points owned by each node."""
        return self._virtual_nodes

    @property
    def nodes(self) -> tuple[str, ...]:
        """Node names in sorted order."""
        return tuple(sorted(self._nodes))

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, node: object) -> bool:
        return isinstance(node, str) and node in self._nodes

    def add_node(self, node: str) -> None:
        """Add ``node``; raise :class:`HashRingError` if it is already present.

        The ring is unchanged if this raises.
        """
        if not isinstance(node, str) or not node:
            raise HashRingError("node must be a non-empty string")
        if node in self._nodes:
            raise HashRingError(f"node already in ring: {node!r}")
        # The index never contains ":", so each (index, node) label is unique.
        added = [
            (_digest(f"{index}:{node}"), node)
            for index in range(self._virtual_nodes)
        ]
        self._points = sorted(self._points + added)
        self._nodes.add(node)

    def remove_node(self, node: str) -> None:
        """Remove ``node``; raise :class:`HashRingError` if it is not present."""
        if node not in self:
            raise HashRingError(f"node not in ring: {node!r}")
        self._points = [point for point in self._points if point[1] != node]
        self._nodes.remove(node)

    def get_node(self, key: str | bytes) -> str:
        """Return the node that owns ``key``."""
        return self._points[self._start(key)][1]

    def get_nodes(self, key: str | bytes, count: int) -> tuple[str, ...]:
        """Return ``count`` distinct nodes for ``key`` in preference order.

        The first entry is :meth:`get_node`; the rest follow clockwise around
        the ring.  ``count`` must be between 1 and the number of nodes.
        """
        start = self._start(key)
        if (
            not isinstance(count, int)
            or isinstance(count, bool)
            or not 1 <= count <= len(self._nodes)
        ):
            raise HashRingError(
                f"count must be an integer from 1 to {len(self._nodes)}"
            )
        found: dict[str, None] = {}
        for offset in range(len(self._points)):
            found[self._points[(start + offset) % len(self._points)][1]] = None
            if len(found) == count:
                break
        return tuple(found)

    def _start(self, key: str | bytes) -> int:
        """Return the index of the first ring point at or after ``key``."""
        digest = _digest(key)
        if not self._points:
            raise HashRingError("ring has no nodes")
        # A 1-tuple sorts before every pair with the same digest.
        return bisect_left(self._points, (digest,)) % len(self._points)


def _digest(value: str | bytes) -> bytes:
    if isinstance(value, str):
        try:
            value = value.encode("utf-8")
        except UnicodeEncodeError:
            raise HashRingError(f"value is not valid UTF-8: {value!r}") from None
    elif not isinstance(value, bytes):
        raise HashRingError(f"key must be str or bytes, got {type(value).__name__}")
    return sha256(value).digest()
