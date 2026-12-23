"""Deterministic consistent hash ring with configurable virtual nodes.

Each physical node is placed on the ring ``virtual_nodes`` times, at the
positions given by hashing ``"<node>#<index>"`` with SHA-256 (the first eight
bytes of the digest, read big-endian).  A key is routed to the first virtual
node at or clockwise after the key's own hash, wrapping around past the top.

Because positions depend only on node names, routing is identical across
processes and independent of the order nodes were added.  Adding a node only
moves keys *to* that node and removing a node only moves the keys it owned,
which is the minimal key movement consistent hashing promises.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left, insort
from collections.abc import Iterable, Mapping

DEFAULT_VIRTUAL_NODES = 100
_HASH_BYTES = 8


class HashRingError(ValueError):
    """Raised for invalid ring configuration, nodes, keys or lookups."""


def hash_key(value: str) -> int:
    """Return the 64-bit ring position of ``value`` derived from SHA-256."""
    if not isinstance(value, str):
        raise HashRingError(f"value must be a str, got {type(value).__name__}")
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:_HASH_BYTES], "big")


def _validate_node(node: object) -> str:
    if not isinstance(node, str):
        raise HashRingError(f"node must be a str, got {type(node).__name__}")
    if not node.strip():
        raise HashRingError("node must be a non-empty string")
    return node


def _validate_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HashRingError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise HashRingError(f"{name} must be >= 1, got {value}")
    return value


class ConsistentHashRing:
    """A consistent hash ring mapping string keys to physical nodes."""

    def __init__(
        self,
        nodes: Iterable[str] = (),
        *,
        virtual_nodes: int = DEFAULT_VIRTUAL_NODES,
    ) -> None:
        self._virtual_nodes = _validate_positive_int("virtual_nodes", virtual_nodes)
        self._nodes: set[str] = set()
        # Sorted (position, node) pairs; ties on position break by node name.
        self._points: list[tuple[int, str]] = []
        for node in nodes:
            self.add_node(node)

    @property
    def virtual_nodes(self) -> int:
        """Number of ring positions assigned to each physical node."""
        return self._virtual_nodes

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
        node = _validate_node(node)
        if node in self._nodes:
            raise HashRingError(f"node {node!r} is already on the ring")
        self._nodes.add(node)
        for index in range(self._virtual_nodes):
            insort(self._points, (hash_key(f"{node}#{index}"), node))

    def remove_node(self, node: str) -> None:
        """Remove ``node`` from the ring; raises if it is not present."""
        node = _validate_node(node)
        if node not in self._nodes:
            raise HashRingError(f"node {node!r} is not on the ring")
        self._nodes.remove(node)
        self._points = [point for point in self._points if point[1] != node]

    def get_node(self, key: str) -> str:
        """Return the node that owns ``key``."""
        return self.get_nodes(key, 1)[0]

    def get_nodes(self, key: str, count: int) -> tuple[str, ...]:
        """Return ``count`` distinct nodes for ``key`` in ring order.

        The first entry is the owner from :meth:`get_node`; the rest are the
        next distinct physical nodes clockwise, suitable as replicas.
        """
        count = _validate_positive_int("count", count)
        if not self._nodes:
            raise HashRingError("cannot route a key on an empty ring")
        if count > len(self._nodes):
            raise HashRingError(
                f"count {count} exceeds the {len(self._nodes)} node(s) on the ring"
            )
        start = bisect_left(self._points, (hash_key(key), ""))
        found: list[str] = []
        total = len(self._points)
        for offset in range(total):
            node = self._points[(start + offset) % total][1]
            if node not in found:
                found.append(node)
                if len(found) == count:
                    break
        return tuple(found)

    def assign(self, keys: Iterable[str]) -> dict[str, str]:
        """Map each key in ``keys`` to its owning node."""
        return {key: self.get_node(key) for key in keys}


def moved_keys(before: Mapping[str, str], after: Mapping[str, str]) -> tuple[str, ...]:
    """Return the sorted keys whose node differs between two assignments.

    Both mappings must cover exactly the same keys.
    """
    if before.keys() != after.keys():
        raise HashRingError("assignments must cover the same keys")
    return tuple(sorted(key for key in before if before[key] != after[key]))
