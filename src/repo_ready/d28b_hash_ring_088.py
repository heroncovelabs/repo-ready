"""Deterministic consistent-hashing ring with virtual nodes and rebalance diffs.

Each physical node is placed on a 64-bit ring at ``vnodes`` points derived
from SHA-256 of ``"<node>#<index>"``.  A key is owned by the first ring point
at or after the key's own hash, wrapping around to the first point.  Ties
between identical ring positions are broken by node name, so identical input
always produces identical placement and ordering.

:func:`rebalance_diff` compares two rings over a fixed key set and reports
which keys move and where.  Only the standard library is used.
"""

from __future__ import annotations

import bisect
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "DEFAULT_VNODES",
    "MAX_VNODES",
    "EmptyRingError",
    "HashRing",
    "KeyMove",
    "RebalanceDiff",
    "hash_position",
    "rebalance_diff",
]

DEFAULT_VNODES = 100
MAX_VNODES = 10_000
_HASH_BITS = 64
_HASH_MASK = (1 << _HASH_BITS) - 1


class EmptyRingError(ValueError):
    """Raised when a placement is requested on a ring without nodes."""


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} is not valid UTF-8 text") from exc
    return value


def _check_node(value: object) -> str:
    node = _check_str(value, "node")
    if not node:
        raise ValueError("node names must be non-empty")
    if "#" in node:
        raise ValueError(f"node name {node!r} must not contain '#'")
    return node


def _check_vnodes(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"vnodes must be an int, not {type(value).__name__}")
    if not 1 <= value <= MAX_VNODES:
        raise ValueError(f"vnodes must be between 1 and {MAX_VNODES}, got {value}")
    return value


def _check_key(value: object) -> str:
    key = _check_str(value, "key")
    if key == "":
        raise ValueError("keys must be non-empty")
    return key


def _check_keys(keys: object) -> tuple[str, ...]:
    if isinstance(keys, (str, bytes)) or not isinstance(keys, Iterable):
        raise TypeError("keys must be an iterable of str")
    checked = tuple(_check_key(key) for key in keys)
    if len(set(checked)) != len(checked):
        raise ValueError("keys must be unique")
    return checked


def hash_position(text: str) -> int:
    """Return the 64-bit ring position of ``text`` (SHA-256 prefix)."""
    _check_str(text, "text")
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & _HASH_MASK


@dataclass(frozen=True)
class HashRing:
    """Immutable consistent-hash ring.

    ``nodes`` are stored sorted by name, so two rings built from the same
    node set (in any order) compare equal and place keys identically.
    """

    nodes: tuple[str, ...]
    vnodes: int = DEFAULT_VNODES
    _points: tuple[tuple[int, str], ...] = ()
    _positions: tuple[int, ...] = ()

    def __init__(self, nodes: Iterable[str] = (), vnodes: int = DEFAULT_VNODES) -> None:
        if isinstance(nodes, (str, bytes)) or not isinstance(nodes, Iterable):
            raise TypeError("nodes must be an iterable of str")
        checked = tuple(_check_node(node) for node in nodes)
        if len(set(checked)) != len(checked):
            raise ValueError("node names must be unique")
        size = _check_vnodes(vnodes)
        ordered = tuple(sorted(checked))
        points = tuple(
            sorted(
                (hash_position(f"{node}#{index}"), node)
                for node in ordered
                for index in range(size)
            )
        )
        object.__setattr__(self, "nodes", ordered)
        object.__setattr__(self, "vnodes", size)
        object.__setattr__(self, "_points", points)
        object.__setattr__(self, "_positions", tuple(p for p, _ in points))

    def __len__(self) -> int:
        return len(self.nodes)

    def node_for(self, key: str) -> str:
        """Return the node that owns ``key``."""
        checked = _check_key(key)
        if not self._points:
            raise EmptyRingError("cannot place a key on a ring with no nodes")
        index = bisect.bisect_left(self._positions, hash_position(checked))
        if index == len(self._points):
            index = 0
        return self._points[index][1]

    def assignments(self, keys: Iterable[str]) -> dict[str, str]:
        """Return ``{key: node}`` for every key, in the order given."""
        checked = _check_keys(keys)
        return {key: self.node_for(key) for key in checked}

    def with_node(self, node: str) -> HashRing:
        """Return a new ring with ``node`` added."""
        return HashRing((*self.nodes, _check_node(node)), self.vnodes)

    def without_node(self, node: str) -> HashRing:
        """Return a new ring with ``node`` removed."""
        name = _check_node(node)
        if name not in self.nodes:
            raise KeyError(f"node {name!r} is not in the ring")
        return HashRing(tuple(n for n in self.nodes if n != name), self.vnodes)


@dataclass(frozen=True)
class KeyMove:
    """A key whose owner changes between two rings."""

    key: str
    source: str
    target: str


@dataclass(frozen=True)
class RebalanceDiff:
    """Result of comparing key placement between two rings.

    ``moves`` is sorted by key.  ``moved`` counts the moves and ``total``
    the keys examined, so ``fraction`` is ``moved / total`` (0.0 when no
    keys were given).
    """

    moves: tuple[KeyMove, ...]
    total: int

    @property
    def moved(self) -> int:
        return len(self.moves)

    @property
    def fraction(self) -> float:
        return self.moved / self.total if self.total else 0.0


def rebalance_diff(old: HashRing, new: HashRing, keys: Iterable[str]) -> RebalanceDiff:
    """Report which of ``keys`` change owner when going from ``old`` to ``new``."""
    if not isinstance(old, HashRing):
        raise TypeError("old must be a HashRing")
    if not isinstance(new, HashRing):
        raise TypeError("new must be a HashRing")
    checked = _check_keys(keys)
    moves = []
    for key in sorted(checked):
        source = old.node_for(key)
        target = new.node_for(key)
        if source != target:
            moves.append(KeyMove(key=key, source=source, target=target))
    return RebalanceDiff(moves=tuple(moves), total=len(checked))
