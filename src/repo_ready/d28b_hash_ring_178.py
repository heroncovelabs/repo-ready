"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-178).

``HashRing`` places string keys onto named nodes.  Each node owns
``vnodes`` points on a 64-bit ring; a key belongs to the first point at or
after its own hash, wrapping around at the end.  Hashes come from SHA-256, so
placement is identical across processes and Python versions (the built-in
``hash`` is salted and is not used).

``rebalance_diff`` compares two rings over a set of keys and reports which
keys change owner.

Only the standard library is used.  Invalid arguments raise ``TypeError`` for
wrong types and ``HashRingError`` (a ``ValueError``) for wrong values;
``EmptyRingError`` is raised when a lookup is attempted on a ring without nodes.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_VNODES",
    "MAX_VNODES",
    "EmptyRingError",
    "HashRing",
    "HashRingError",
    "KeyMove",
    "RebalanceDiff",
    "hash_point",
    "rebalance_diff",
]

DEFAULT_VNODES = 100
MAX_VNODES = 10_000

_POINT_BYTES = 8


class HashRingError(ValueError):
    """Raised when an argument has a wrong value (for example a duplicate node)."""


class EmptyRingError(HashRingError):
    """Raised when a lookup is made on a ring that has no nodes."""


def hash_point(value: str) -> int:
    """Return the 64-bit ring position of ``value`` (SHA-256, big-endian prefix)."""
    if type(value) is not str:
        raise TypeError(f"value must be str, not {type(value).__name__}")
    try:
        data = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise HashRingError("value is not valid UTF-8 text") from exc
    return int.from_bytes(hashlib.sha256(data).digest()[:_POINT_BYTES], "big")


def _check_key(key: object, label: str) -> str:
    if type(key) is not str:
        raise TypeError(f"{label} must be str, not {type(key).__name__}")
    return key


@dataclass(frozen=True)
class HashRing:
    """An immutable consistent-hash ring.

    ``nodes`` is stored sorted, so rings built from the same set of names in
    any order are equal.  Node names must be non-empty ``str`` values and must
    be unique.  ``vnodes`` is the number of ring points per node, between 1
    and ``MAX_VNODES``.
    """

    nodes: tuple[str, ...] = ()
    vnodes: int = DEFAULT_VNODES
    _hashes: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _owners: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.nodes, (tuple, list)):
            raise TypeError(f"nodes must be a tuple or list, not {type(self.nodes).__name__}")
        names = list(self.nodes)
        for name in names:
            if type(name) is not str:
                raise TypeError(f"node names must be str, not {type(name).__name__}")
            if name == "":
                raise HashRingError("node names must be non-empty")
        if len(set(names)) != len(names):
            raise HashRingError("node names must be unique")
        if type(self.vnodes) is not int:
            raise TypeError(f"vnodes must be int, not {type(self.vnodes).__name__}")
        if not 1 <= self.vnodes <= MAX_VNODES:
            raise HashRingError(f"vnodes must be between 1 and {MAX_VNODES}")

        points: list[tuple[int, str]] = []
        for name in names:
            for index in range(self.vnodes):
                points.append((hash_point(f"{name}#{index}"), name))
        points.sort()

        object.__setattr__(self, "nodes", tuple(sorted(names)))
        object.__setattr__(self, "_hashes", tuple(p for p, _ in points))
        object.__setattr__(self, "_owners", tuple(n for _, n in points))

    def lookup(self, key: str) -> str:
        """Return the node that owns ``key``."""
        _check_key(key, "key")
        if not self.nodes:
            raise EmptyRingError("cannot look up a key on a ring with no nodes")
        position = bisect_left(self._hashes, hash_point(key))
        if position == len(self._hashes):
            position = 0
        return self._owners[position]

    def lookup_n(self, key: str, count: int) -> tuple[str, ...]:
        """Return the first ``count`` distinct nodes clockwise from ``key``.

        ``count`` must be between 1 and the number of nodes.
        """
        _check_key(key, "key")
        if type(count) is not int:
            raise TypeError(f"count must be int, not {type(count).__name__}")
        if not self.nodes:
            raise EmptyRingError("cannot look up a key on a ring with no nodes")
        if not 1 <= count <= len(self.nodes):
            raise HashRingError(f"count must be between 1 and {len(self.nodes)}")
        start = bisect_left(self._hashes, hash_point(key))
        chosen: list[str] = []
        for offset in range(len(self._owners)):
            owner = self._owners[(start + offset) % len(self._owners)]
            if owner not in chosen:
                chosen.append(owner)
                if len(chosen) == count:
                    break
        return tuple(chosen)


@dataclass(frozen=True)
class KeyMove:
    """A key whose owning node differs between two rings."""

    key: str
    source: str
    target: str


@dataclass(frozen=True)
class RebalanceDiff:
    """Result of comparing key ownership between two rings.

    ``moves`` lists the moved keys in the order they were given.  ``total``
    is the number of keys examined, counting repeated keys each time.
    """

    moves: tuple[KeyMove, ...]
    total: int

    @property
    def moved(self) -> int:
        return len(self.moves)

    @property
    def unchanged(self) -> int:
        return self.total - len(self.moves)

    @property
    def moved_fraction(self) -> float:
        return len(self.moves) / self.total if self.total else 0.0


def rebalance_diff(old: HashRing, new: HashRing, keys: Iterable[str]) -> RebalanceDiff:
    """Report which of ``keys`` change owner when the ring goes from ``old`` to ``new``."""
    if not isinstance(old, HashRing):
        raise TypeError(f"old must be HashRing, not {type(old).__name__}")
    if not isinstance(new, HashRing):
        raise TypeError(f"new must be HashRing, not {type(new).__name__}")
    if isinstance(keys, (str, bytes)) or not isinstance(keys, Iterable):
        raise TypeError("keys must be an iterable of str, not a single string")
    checked = tuple(_check_key(k, "each key") for k in keys)

    moves: list[KeyMove] = []
    for key in checked:
        source = old.lookup(key)
        target = new.lookup(key)
        if source != target:
            moves.append(KeyMove(key=key, source=source, target=target))
    return RebalanceDiff(moves=tuple(moves), total=len(checked))
