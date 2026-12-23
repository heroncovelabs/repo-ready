"""Deterministic consistent hash ring with configurable virtual nodes.

Every physical node is placed on a 64-bit ring at ``vnodes`` points, each
derived from the SHA-256 digest of ``"<node>#<index>"``.  A key is routed to
the first virtual point at or clockwise after the key's own SHA-256 position,
wrapping around at the end of the ring.

Because a node's points depend only on its own name, adding a node moves only
the keys that now land on the new node, and removing a node moves only the
keys it owned; every other key keeps its assignment.  Routing is fully
deterministic across processes and platforms (no use of :func:`hash`).
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable, Mapping

DEFAULT_VNODES = 100


class HashRingError(ValueError):
    """Raised for invalid ring configuration or arguments."""


class EmptyRingError(LookupError):
    """Raised when routing a key on a ring that has no nodes."""


def ring_position(value: str | bytes) -> int:
    """Return the 64-bit ring position of ``value`` from its SHA-256 digest."""
    if isinstance(value, str):
        data = value.encode("utf-8")
    elif isinstance(value, bytes):
        data = value
    else:
        raise TypeError(f"key must be str or bytes, got {type(value).__name__}")
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big")


def _validate_vnodes(vnodes: object) -> int:
    if isinstance(vnodes, bool) or not isinstance(vnodes, int):
        raise HashRingError(f"vnodes must be an int, got {type(vnodes).__name__}")
    if vnodes < 1:
        raise HashRingError(f"vnodes must be >= 1, got {vnodes}")
    return vnodes


def _validate_node(node: object) -> str:
    if not isinstance(node, str):
        raise HashRingError(f"node must be a str, got {type(node).__name__}")
    if not node.strip():
        raise HashRingError("node must be a non-empty string")
    return node


class HashRing:
    """Consistent hash ring mapping keys to node names."""

    def __init__(
        self, nodes: Iterable[str] = (), *, vnodes: int = DEFAULT_VNODES
    ) -> None:
        self._default_vnodes = _validate_vnodes(vnodes)
        self._node_vnodes: dict[str, int] = {}
        self._points: list[tuple[int, str]] = []
        self._positions: list[int] = []
        for node in nodes:
            self.add_node(node)

    @property
    def default_vnodes(self) -> int:
        """Virtual node count used when :meth:`add_node` is not given one."""
        return self._default_vnodes

    @property
    def nodes(self) -> tuple[str, ...]:
        """Physical node names, sorted."""
        return tuple(sorted(self._node_vnodes))

    def vnodes_for(self, node: str) -> int:
        """Return the number of virtual points owned by ``node``."""
        try:
            return self._node_vnodes[node]
        except KeyError:
            raise KeyError(f"unknown node: {node!r}") from None

    def __len__(self) -> int:
        return len(self._node_vnodes)

    def __contains__(self, node: object) -> bool:
        return node in self._node_vnodes

    def add_node(self, node: str, vnodes: int | None = None) -> None:
        """Add ``node`` with ``vnodes`` points (defaults to the ring setting)."""
        node = _validate_node(node)
        count = self._default_vnodes if vnodes is None else _validate_vnodes(vnodes)
        if node in self._node_vnodes:
            raise HashRingError(f"node already present: {node!r}")
        self._node_vnodes[node] = count
        self._points.extend(
            (ring_position(f"{node}#{index}"), node) for index in range(count)
        )
        self._rebuild()

    def remove_node(self, node: str) -> None:
        """Remove ``node`` and all of its virtual points."""
        if node not in self._node_vnodes:
            raise KeyError(f"unknown node: {node!r}")
        del self._node_vnodes[node]
        self._points = [point for point in self._points if point[1] != node]
        self._rebuild()

    def get_node(self, key: str | bytes) -> str:
        """Return the node responsible for ``key``."""
        position = ring_position(key)
        if not self._points:
            raise EmptyRingError("cannot route a key on an empty ring")
        index = bisect_left(self._positions, position)
        if index == len(self._points):
            index = 0
        return self._points[index][1]

    def assign(self, keys: Iterable[str | bytes]) -> dict[str | bytes, str]:
        """Return a mapping of each key to its node, in input order."""
        return {key: self.get_node(key) for key in keys}

    def _rebuild(self) -> None:
        # Sorting by (position, node) keeps rare position collisions deterministic.
        self._points.sort()
        self._positions = [position for position, _ in self._points]


def moved_keys(
    before: Mapping[str | bytes, str], after: Mapping[str | bytes, str]
) -> list[str | bytes]:
    """Return keys present in both mappings whose node changed, in ``before`` order."""
    return [key for key, node in before.items() if key in after and after[key] != node]
