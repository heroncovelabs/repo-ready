"""Deterministic consistent hash ring with virtual nodes (SHA-256)."""

from __future__ import annotations

import hashlib
from bisect import bisect_right
from collections.abc import Iterable

DEFAULT_VNODES = 100


class HashRingError(ValueError):
    """Raised for invalid ring input."""


def hash_key(key: str) -> int:
    """Return the 256-bit SHA-256 position of ``key`` as an integer."""
    if not isinstance(key, str):
        raise HashRingError("key must be a string")
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest(), "big")


def _check_node(node: str) -> None:
    if not isinstance(node, str) or not node:
        raise HashRingError("node name must be a non-empty string")


def _check_vnodes(vnodes: int) -> None:
    if isinstance(vnodes, bool) or not isinstance(vnodes, int) or vnodes < 1:
        raise HashRingError("vnodes must be a positive integer")


class HashRing:
    """Consistent hash ring; adding/removing a node only moves its own keys."""

    def __init__(self, nodes: Iterable[str] = (), vnodes: int = DEFAULT_VNODES) -> None:
        _check_vnodes(vnodes)
        if isinstance(nodes, str):
            raise HashRingError("nodes must be an iterable of strings, not a string")
        self._vnodes = vnodes
        self._nodes: set[str] = set()
        self._points: list[tuple[int, str]] = []
        self._hashes: list[int] = []
        for node in nodes:
            self.add_node(node)

    @property
    def vnodes(self) -> int:
        return self._vnodes

    @property
    def nodes(self) -> list[str]:
        return sorted(self._nodes)

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, node: object) -> bool:
        return node in self._nodes

    def _rebuild(self) -> None:
        self._hashes = [p[0] for p in self._points]

    def add_node(self, node: str) -> None:
        _check_node(node)
        if node in self._nodes:
            raise HashRingError(f"node already present: {node!r}")
        self._nodes.add(node)
        for i in range(self._vnodes):
            self._points.append((hash_key(f"{node}#{i}"), node))
        self._points.sort()
        self._rebuild()

    def remove_node(self, node: str) -> None:
        _check_node(node)
        if node not in self._nodes:
            raise HashRingError(f"unknown node: {node!r}")
        self._nodes.discard(node)
        self._points = [p for p in self._points if p[1] != node]
        self._rebuild()

    def get_node(self, key: str) -> str:
        """Return the node owning ``key`` (first point clockwise)."""
        h = hash_key(key)
        if not self._points:
            raise HashRingError("ring is empty")
        idx = bisect_right(self._hashes, h)
        if idx == len(self._points):
            idx = 0
        return self._points[idx][1]

    def route_many(self, keys: Iterable[str]) -> dict[str, str]:
        return {k: self.get_node(k) for k in keys}
