"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-148).

Every node is placed on a 64-bit ring at ``vnodes`` points derived from
SHA-256, so placement is identical across processes, platforms, and Python
hash seeds. A key belongs to the first point clockwise from its own hash.
``rebalance_diff`` reports which keys change owner between two rings.
Standard library only.
"""

from __future__ import annotations

import bisect
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_VNODES = 64
MAX_VNODES = 4096
MAX_NAME_LENGTH = 256


class HashRingError(ValueError):
    """Raised when ring inputs are malformed."""


@dataclass(frozen=True)
class HashRing:
    """An immutable ring: sorted ``(position, node)`` points for ``nodes``."""

    nodes: tuple[str, ...]
    vnodes: int
    points: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class Move:
    """A key whose owner changes; ``None`` means the ring had no nodes."""

    key: str
    source: str | None
    target: str | None


def hash_position(value: str) -> int:
    """Return the 64-bit ring position of ``value``."""
    if not isinstance(value, str):
        raise HashRingError(f"value must be a string, got {type(value).__name__}")
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")


def build_ring(nodes: Iterable[str], vnodes: int = DEFAULT_VNODES) -> HashRing:
    """Build a ring placing each node at ``vnodes`` virtual points.

    Node order does not affect placement; an empty ``nodes`` gives an empty ring.
    """
    if isinstance(vnodes, bool) or not isinstance(vnodes, int):
        raise HashRingError(f"vnodes must be an integer, got {type(vnodes).__name__}")
    if not 1 <= vnodes <= MAX_VNODES:
        raise HashRingError(f"vnodes must be between 1 and {MAX_VNODES}, got {vnodes}")
    if isinstance(nodes, str) or not isinstance(nodes, Iterable):
        raise HashRingError("nodes must be an iterable of strings")
    names = tuple(sorted(_validate_node(node) for node in nodes))
    for previous, current in zip(names, names[1:]):
        if previous == current:
            raise HashRingError(f"duplicate node: {current!r}")
    points = sorted((hash_position(f"{node}#{index}"), node) for node in names for index in range(vnodes))
    return HashRing(nodes=names, vnodes=vnodes, points=tuple(points))


def locate(ring: HashRing, key: str) -> str:
    """Return the node owning ``key``."""
    if not isinstance(ring, HashRing):
        raise HashRingError(f"ring must be a HashRing, got {type(ring).__name__}")
    if not ring.points:
        raise HashRingError("cannot locate a key on an empty ring")
    position = hash_position(_validate_key(key))
    index = bisect.bisect_left(ring.points, (position, ""))
    return ring.points[index % len(ring.points)][1]


def assign(ring: HashRing, keys: Iterable[str]) -> dict[str, str]:
    """Map each distinct key to its owner, ordered by key."""
    return {key: locate(ring, key) for key in _validate_keys(keys)}


def rebalance_diff(old: HashRing, new: HashRing, keys: Iterable[str]) -> tuple[Move, ...]:
    """Return the keys whose owner differs between ``old`` and ``new``, ordered by key."""
    for name, ring in (("old", old), ("new", new)):
        if not isinstance(ring, HashRing):
            raise HashRingError(f"{name} must be a HashRing, got {type(ring).__name__}")
    moves = []
    for key in _validate_keys(keys):
        source = locate(old, key) if old.points else None
        target = locate(new, key) if new.points else None
        if source != target:
            moves.append(Move(key=key, source=source, target=target))
    return tuple(moves)


def _validate_node(node: object) -> str:
    if not isinstance(node, str):
        raise HashRingError(f"node must be a string, got {type(node).__name__}")
    if not node or node != node.strip():
        raise HashRingError(f"node must be non-empty without surrounding whitespace: {node!r}")
    if len(node) > MAX_NAME_LENGTH or not node.isprintable():
        raise HashRingError(f"node must be at most {MAX_NAME_LENGTH} printable characters: {node!r}")
    return node


def _validate_key(key: object) -> str:
    if not isinstance(key, str):
        raise HashRingError(f"key must be a string, got {type(key).__name__}")
    return key


def _validate_keys(keys: Iterable[str]) -> list[str]:
    if isinstance(keys, str) or not isinstance(keys, Iterable):
        raise HashRingError("keys must be an iterable of strings")
    return sorted({_validate_key(key) for key in keys})
