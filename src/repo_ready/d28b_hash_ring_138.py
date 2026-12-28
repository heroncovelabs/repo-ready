"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-138).

``HashRing`` places string keys on a 64-bit hash circle.  Each physical node
contributes ``vnodes`` virtual points; a key belongs to the first point at or
after its hash, wrapping around.  Hashing uses SHA-256 rather than Python's
randomised ``hash()``, so the same nodes and keys always produce the same
placement in every process.

``rebalance_diff`` compares the owners of a set of keys under two rings and
reports which keys would move and between which nodes.

Only the standard library is used.  Invalid arguments raise
``HashRingError`` (a ``ValueError``) naming the offending argument.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "HashRing",
    "HashRingError",
    "KeyMove",
    "RebalanceDiff",
    "hash_key",
    "rebalance_diff",
]

DEFAULT_VNODES = 100
MAX_VNODES = 100_000
_HASH_BITS = 64


class HashRingError(ValueError):
    """Raised for malformed arguments or invalid ring operations."""


def hash_key(value: str) -> int:
    """Return the stable 64-bit position of ``value`` on the ring."""
    if not isinstance(value, str):
        raise HashRingError(f"value must be a str, not {type(value).__name__}")
    digest = hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).digest()
    return int.from_bytes(digest[: _HASH_BITS // 8], "big")


def _check_node(node: object) -> str:
    if not isinstance(node, str):
        raise HashRingError(f"node must be a str, not {type(node).__name__}")
    if not node:
        raise HashRingError("node must be a non-empty str")
    return node


def _check_vnodes(vnodes: object) -> int:
    if type(vnodes) is not int:
        raise HashRingError(f"vnodes must be an int, not {type(vnodes).__name__}")
    if not 1 <= vnodes <= MAX_VNODES:
        raise HashRingError(f"vnodes must be between 1 and {MAX_VNODES}, got {vnodes}")
    return vnodes


def _check_key(key: object, argument: str = "key") -> str:
    if not isinstance(key, str):
        raise HashRingError(f"{argument} must be a str, not {type(key).__name__}")
    return key


class HashRing:
    """A mutable consistent-hash ring.

    ``nodes`` is an iterable of distinct non-empty strings.  Iteration order of
    the input does not matter: placement depends only on the set of nodes and
    ``vnodes``.
    """

    def __init__(self, nodes: Iterable[str] = (), vnodes: int = DEFAULT_VNODES) -> None:
        if isinstance(nodes, (str, bytes)):
            raise HashRingError("nodes must be an iterable of str, not a single string")
        if not isinstance(nodes, Iterable):
            raise HashRingError(f"nodes must be an iterable, not {type(nodes).__name__}")
        self._vnodes = _check_vnodes(vnodes)
        self._nodes: set[str] = set()
        self._hashes: list[int] = []
        self._owners: list[str] = []
        for node in nodes:
            self.add_node(node)

    @property
    def vnodes(self) -> int:
        """Number of virtual points per physical node."""
        return self._vnodes

    @property
    def nodes(self) -> tuple[str, ...]:
        """Physical nodes in sorted order."""
        return tuple(sorted(self._nodes))

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, node: object) -> bool:
        return isinstance(node, str) and node in self._nodes

    def __repr__(self) -> str:
        return f"HashRing(nodes={list(self.nodes)!r}, vnodes={self._vnodes})"

    def add_node(self, node: str) -> None:
        """Add ``node`` and its virtual points.  Duplicates are an error."""
        name = _check_node(node)
        if name in self._nodes:
            raise HashRingError(f"node {name!r} is already on the ring")
        self._nodes.add(name)
        self._rebuild()

    def remove_node(self, node: str) -> None:
        """Remove ``node`` and its virtual points.  Unknown nodes are an error."""
        name = _check_node(node)
        if name not in self._nodes:
            raise HashRingError(f"node {name!r} is not on the ring")
        self._nodes.remove(name)
        self._rebuild()

    def _rebuild(self) -> None:
        points: list[tuple[int, str]] = []
        for name in self._nodes:
            for index in range(self._vnodes):
                points.append((hash_key(f"{name}#{index}"), name))
        # Sorting by (position, name) makes ties between equal positions stable.
        points.sort()
        self._hashes = [position for position, _ in points]
        self._owners = [owner for _, owner in points]

    def get_node(self, key: str) -> str:
        """Return the node that owns ``key``."""
        name = _check_key(key)
        if not self._nodes:
            raise HashRingError("cannot look up a key on an empty ring")
        index = bisect_left(self._hashes, hash_key(name))
        if index == len(self._hashes):
            index = 0
        return self._owners[index]

    def get_nodes(self, key: str, count: int) -> tuple[str, ...]:
        """Return ``count`` distinct nodes for ``key``, in clockwise order.

        The first element is the owner returned by ``get_node``; the rest are
        the replicas that follow it on the ring.
        """
        name = _check_key(key)
        if type(count) is not int:
            raise HashRingError(f"count must be an int, not {type(count).__name__}")
        if not self._nodes:
            raise HashRingError("cannot look up a key on an empty ring")
        if not 1 <= count <= len(self._nodes):
            raise HashRingError(
                f"count must be between 1 and {len(self._nodes)} (node count), got {count}"
            )
        start = bisect_left(self._hashes, hash_key(name))
        found: list[str] = []
        total = len(self._hashes)
        for offset in range(total):
            owner = self._owners[(start + offset) % total]
            if owner not in found:
                found.append(owner)
                if len(found) == count:
                    break
        return tuple(found)


@dataclass(frozen=True)
class KeyMove:
    """A key whose owner differs between the old and new ring."""

    key: str
    source: str
    target: str


@dataclass(frozen=True)
class RebalanceDiff:
    """Result of comparing key ownership under two rings.

    ``moves`` is sorted by key.  ``stayed`` counts keys with the same owner in
    both rings.  ``total`` is the number of keys examined.
    """

    moves: tuple[KeyMove, ...]
    stayed: int
    total: int

    @property
    def moved(self) -> int:
        """Number of keys whose owner changed."""
        return len(self.moves)

    @property
    def moved_fraction(self) -> float:
        """Share of examined keys that moved; ``0.0`` when no keys were given."""
        return self.moved / self.total if self.total else 0.0


def rebalance_diff(old: HashRing, new: HashRing, keys: Iterable[str]) -> RebalanceDiff:
    """Compare where each key lives under ``old`` and ``new``.

    ``keys`` must be an iterable of distinct ``str`` values; a bare string is
    rejected because it would be iterated character by character.  Both rings
    must be non-empty whenever ``keys`` is non-empty.
    """
    if not isinstance(old, HashRing):
        raise HashRingError(f"old must be a HashRing, not {type(old).__name__}")
    if not isinstance(new, HashRing):
        raise HashRingError(f"new must be a HashRing, not {type(new).__name__}")
    if isinstance(keys, (str, bytes)):
        raise HashRingError("keys must be an iterable of str, not a single string")
    if not isinstance(keys, Iterable):
        raise HashRingError(f"keys must be an iterable, not {type(keys).__name__}")

    seen: set[str] = set()
    moves: list[KeyMove] = []
    stayed = 0
    for raw in keys:
        key = _check_key(raw, "each key")
        if key in seen:
            raise HashRingError(f"duplicate key {key!r}")
        seen.add(key)
        source = old.get_node(key)
        target = new.get_node(key)
        if source == target:
            stayed += 1
        else:
            moves.append(KeyMove(key=key, source=source, target=target))
    moves.sort(key=lambda move: move.key)
    return RebalanceDiff(moves=tuple(moves), stayed=stayed, total=len(seen))
