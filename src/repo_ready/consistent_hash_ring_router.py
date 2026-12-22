"""Deterministic consistent hash ring with virtual nodes (SHA-256).

Each node is placed on the ring at ``vnodes`` positions derived from
``sha256("<node>#<index>")``.  A key is routed to the first position clockwise
from ``sha256(key)``.  Adding or removing a node only moves keys adjacent to
that node's positions.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_right, insort
from collections.abc import Iterable


class HashRingError(ValueError):
    """Raised for invalid ring input or state."""


def hash_position(value: str) -> int:
    """Return the 256-bit ring position of ``value``."""
    if not isinstance(value, str):
        raise HashRingError("value must be a string")
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest(), "big")


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str) or isinstance(name, bool) or not name:
        raise HashRingError(f"{what} must be a non-empty string")
    return name


class ConsistentHashRing:
    """Consistent hash ring with a configurable virtual node count."""

    def __init__(self, nodes: Iterable[str] = (), vnodes: int = 100) -> None:
        if isinstance(vnodes, bool) or not isinstance(vnodes, int) or vnodes < 1:
            raise HashRingError("vnodes must be a positive integer")
        self._vnodes = vnodes
        self._nodes: set[str] = set()
        self._points: list[tuple[int, str]] = []
        if isinstance(nodes, str):
            raise HashRingError("nodes must be an iterable of strings, not a string")
        for node in nodes:
            self.add_node(node)

    @property
    def vnodes(self) -> int:
        return self._vnodes

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(sorted(self._nodes))

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, node: object) -> bool:
        return node in self._nodes

    def add_node(self, node: str) -> None:
        _check_name(node, "node")
        if node in self._nodes:
            raise HashRingError(f"node already present: {node!r}")
        self._nodes.add(node)
        for i in range(self._vnodes):
            insort(self._points, (hash_position(f"{node}#{i}"), node))

    def remove_node(self, node: str) -> None:
        _check_name(node, "node")
        if node not in self._nodes:
            raise HashRingError(f"unknown node: {node!r}")
        self._nodes.remove(node)
        self._points = [p for p in self._points if p[1] != node]

    def get_node(self, key: str) -> str:
        """Return the node owning ``key``."""
        _check_name(key, "key")
        if not self._points:
            raise HashRingError("ring has no nodes")
        idx = bisect_right(self._points, (hash_position(key), "\U0010ffff" * 4))
        if idx == len(self._points):
            idx = 0
        return self._points[idx][1]

    def get_nodes(self, key: str, count: int) -> tuple[str, ...]:
        """Return ``count`` distinct nodes clockwise from ``key``."""
        _check_name(key, "key")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise HashRingError("count must be a positive integer")
        if count > len(self._nodes):
            raise HashRingError("count exceeds number of nodes")
        start = bisect_right(self._points, (hash_position(key), "\U0010ffff" * 4))
        out: list[str] = []
        n = len(self._points)
        for off in range(n):
            node = self._points[(start + off) % n][1]
            if node not in out:
                out.append(node)
                if len(out) == count:
                    break
        return tuple(out)

    def assign(self, keys: Iterable[str]) -> dict[str, str]:
        """Map each key to its node."""
        if isinstance(keys, str):
            raise HashRingError("keys must be an iterable of strings")
        return {k: self.get_node(k) for k in keys}
