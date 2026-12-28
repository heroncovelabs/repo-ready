"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-188).

A :class:`HashRing` places every :class:`RingNode` on a 64-bit ring
``weight * vnodes`` times.  Each virtual node sits at the SHA-256 position of
``"<name>#<index>"``; a key is owned by the first virtual node at or after the
key's own position, wrapping around at the end of the ring.  Ties between
equal positions are broken by node name, so placement never depends on input
order, ``PYTHONHASHSEED`` or the platform.

:func:`rebalance_diff` compares two rings over a set of keys and reports the
:class:`KeyMove` entries for keys whose owner changed, sorted by key.

All public entry points validate their inputs strictly and raise
:class:`HashRingError` (a :class:`ValueError`) for anything malformed.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass, field

RING_SIZE = 2**64
DEFAULT_VNODES = 64
MAX_VNODES = 1024
MAX_WEIGHT = 1000


class HashRingError(ValueError):
    """Raised for malformed nodes, rings or keys."""


def _check_int(value: object, name: str, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HashRingError(f"{name} must be an int, got {type(value).__name__}")
    if not 1 <= value <= upper:
        raise HashRingError(f"{name} must be between 1 and {upper}, got {value}")
    return value


def _check_key(key: object) -> str:
    if not isinstance(key, str):
        raise HashRingError(f"key must be a str, got {type(key).__name__}")
    return key


def hash_position(value: str) -> int:
    """Return the ring position of ``value``: the first 8 bytes of its SHA-256."""
    digest = hashlib.sha256(_check_key(value).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass(frozen=True)
class RingNode:
    """A physical node; ``weight`` multiplies its share of virtual nodes."""

    name: str
    weight: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise HashRingError("node name must be a non-empty string")
        if self.name != self.name.strip() or any(not ch.isprintable() for ch in self.name):
            raise HashRingError(f"node name {self.name!r} has surrounding whitespace or control characters")
        _check_int(self.weight, "weight", MAX_WEIGHT)


@dataclass(frozen=True)
class KeyMove:
    """A key whose owner changed between two rings."""

    key: str
    source: str
    target: str


@dataclass(frozen=True)
class HashRing:
    """An immutable ring; ``nodes`` are stored sorted by name."""

    nodes: tuple[RingNode, ...] = ()
    vnodes: int = DEFAULT_VNODES
    _positions: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _owners: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _check_int(self.vnodes, "vnodes", MAX_VNODES)
        if isinstance(self.nodes, (str, bytes)) or not isinstance(self.nodes, Iterable):
            raise HashRingError("nodes must be an iterable of RingNode")
        nodes = tuple(self.nodes)
        for node in nodes:
            if not isinstance(node, RingNode):
                raise HashRingError(f"nodes must be RingNode instances, got {type(node).__name__}")
        names = [node.name for node in nodes]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise HashRingError(f"duplicate node names: {', '.join(duplicates)}")

        ordered = tuple(sorted(nodes, key=lambda node: node.name))
        points = sorted(
            (hash_position(f"{node.name}#{index}"), node.name)
            for node in ordered
            for index in range(node.weight * self.vnodes)
        )
        object.__setattr__(self, "nodes", ordered)
        object.__setattr__(self, "_positions", tuple(position for position, _ in points))
        object.__setattr__(self, "_owners", tuple(name for _, name in points))

    @property
    def node_names(self) -> tuple[str, ...]:
        """Node names in sorted order."""
        return tuple(node.name for node in self.nodes)

    def __len__(self) -> int:
        """Number of virtual nodes on the ring."""
        return len(self._positions)

    def _start_index(self, key: str) -> int:
        if not self._positions:
            raise HashRingError("cannot place a key on an empty ring")
        return bisect_left(self._positions, hash_position(key)) % len(self._positions)

    def locate(self, key: str) -> str:
        """Return the name of the node that owns ``key``."""
        return self._owners[self._start_index(key)]

    def preference_list(self, key: str, count: int) -> tuple[str, ...]:
        """Return up to ``count`` distinct node names for ``key``, owner first."""
        _check_int(count, "count", MAX_WEIGHT * MAX_VNODES)
        start = self._start_index(key)
        wanted = min(count, len(self.nodes))
        chosen: list[str] = []
        for offset in range(len(self._owners)):
            owner = self._owners[(start + offset) % len(self._owners)]
            if owner not in chosen:
                chosen.append(owner)
                if len(chosen) == wanted:
                    break
        return tuple(chosen)

    def assign(self, keys: Iterable[str]) -> dict[str, str]:
        """Map each distinct key to its owner, with keys in sorted order."""
        return {key: self.locate(key) for key in _sorted_keys(keys)}

    def with_node(self, node: RingNode) -> HashRing:
        """Return a new ring that also contains ``node``."""
        return HashRing((*self.nodes, node), self.vnodes)

    def without_node(self, name: str) -> HashRing:
        """Return a new ring with the node called ``name`` removed."""
        if name not in self.node_names:
            raise HashRingError(f"unknown node: {name!r}")
        return HashRing(tuple(node for node in self.nodes if node.name != name), self.vnodes)


def _sorted_keys(keys: Iterable[str]) -> list[str]:
    if isinstance(keys, (str, bytes)) or not isinstance(keys, Iterable):
        raise HashRingError("keys must be an iterable of str, not a single value")
    return sorted({_check_key(key) for key in keys})


def rebalance_diff(old: HashRing, new: HashRing, keys: Iterable[str]) -> tuple[KeyMove, ...]:
    """Return the moves for ``keys`` whose owner differs between ``old`` and ``new``.

    Keys are de-duplicated and the moves are sorted by key.  An empty key set
    yields no moves even when a ring is empty.
    """
    if not isinstance(old, HashRing) or not isinstance(new, HashRing):
        raise HashRingError("old and new must be HashRing instances")
    moves = []
    for key in _sorted_keys(keys):
        source, target = old.locate(key), new.locate(key)
        if source != target:
            moves.append(KeyMove(key, source, target))
    return tuple(moves)
