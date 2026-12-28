"""Deterministic consistent-hashing ring with virtual nodes (variant d28b-028).

Each physical node is projected onto a 64-bit ring as ``replicas * weight``
virtual nodes.  A key belongs to the first virtual node at or after the key's
own ring position, wrapping around at the end.  Positions are derived from
SHA-256, so placements are identical across processes, platforms and Python
hash seeds.  Ties between equal positions are broken by node name and replica
index, keeping the ring order total and reproducible.

:func:`rebalance_diff` compares the placement of a set of keys on two rings
and reports which keys move, which is the usual way to preview the effect of
adding, removing or re-weighting nodes.
"""

from __future__ import annotations

import bisect
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_REPLICAS = 64
MAX_REPLICAS = 1024
MAX_WEIGHT = 100
RING_SIZE = 2**64


class HashRingError(ValueError):
    """Raised when ring inputs are malformed or a lookup cannot be served."""


@dataclass(frozen=True)
class RingNode:
    """A physical node and its relative weight on the ring."""

    name: str
    weight: int = 1

    def __post_init__(self) -> None:
        _check_name(self.name, "node name")
        if isinstance(self.weight, bool) or not isinstance(self.weight, int):
            raise HashRingError("node weight must be an integer")
        if not 1 <= self.weight <= MAX_WEIGHT:
            raise HashRingError(f"node weight must be between 1 and {MAX_WEIGHT}")


@dataclass(frozen=True, order=True)
class VirtualNode:
    """One position on the ring owned by a physical node."""

    point: int
    node: str
    replica: int


@dataclass(frozen=True)
class HashRing:
    """An immutable ring of virtual nodes sorted by position."""

    nodes: tuple[RingNode, ...]
    replicas: int
    vnodes: tuple[VirtualNode, ...]

    @property
    def node_names(self) -> tuple[str, ...]:
        return tuple(node.name for node in self.nodes)

    def locate(self, key: str) -> str:
        """Return the name of the node owning ``key``."""
        _check_name(key, "key")
        if not self.vnodes:
            raise HashRingError("cannot locate a key on an empty ring")
        index = bisect.bisect_left(self.vnodes, hash_point(key), key=lambda vnode: vnode.point)
        return self.vnodes[index % len(self.vnodes)].node


@dataclass(frozen=True)
class KeyMove:
    """A key whose owner differs between two rings; ``None`` means unowned."""

    key: str
    source: str | None
    target: str | None


@dataclass(frozen=True)
class RebalanceDiff:
    """Result of comparing key placement on two rings."""

    moves: tuple[KeyMove, ...]
    unchanged: int

    @property
    def moved(self) -> int:
        return len(self.moves)

    @property
    def total(self) -> int:
        return self.moved + self.unchanged


def hash_point(label: str) -> int:
    """Return the deterministic 64-bit ring position of ``label``."""
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def build_ring(
    nodes: Iterable[RingNode | str], replicas: int = DEFAULT_REPLICAS
) -> HashRing:
    """Build a ring from ``nodes``; plain strings are nodes of weight 1.

    Nodes are stored sorted by name, so input order never affects the ring.
    """
    if isinstance(replicas, bool) or not isinstance(replicas, int):
        raise HashRingError("replicas must be an integer")
    if not 1 <= replicas <= MAX_REPLICAS:
        raise HashRingError(f"replicas must be between 1 and {MAX_REPLICAS}")
    if isinstance(nodes, (str, bytes)):
        raise HashRingError("nodes must be an iterable of node names or RingNode")

    parsed: dict[str, RingNode] = {}
    for item in nodes:
        if isinstance(item, str):
            item = RingNode(item)
        elif not isinstance(item, RingNode):
            raise HashRingError("nodes must be node names or RingNode instances")
        if item.name in parsed:
            raise HashRingError(f"duplicate node name: {item.name!r}")
        parsed[item.name] = item

    ordered = tuple(parsed[name] for name in sorted(parsed))
    vnodes = sorted(
        VirtualNode(hash_point(f"{node.name}#{replica}"), node.name, replica)
        for node in ordered
        for replica in range(replicas * node.weight)
    )
    return HashRing(nodes=ordered, replicas=replicas, vnodes=tuple(vnodes))


def place_keys(ring: HashRing, keys: Iterable[str]) -> dict[str, str]:
    """Map each distinct key to its owning node, ordered by key."""
    return {key: ring.locate(key) for key in _unique_keys(keys)}


def node_loads(ring: HashRing, keys: Iterable[str]) -> dict[str, int]:
    """Count distinct keys per node; every node is listed, in name order."""
    loads = dict.fromkeys(ring.node_names, 0)
    for owner in place_keys(ring, keys).values():
        loads[owner] += 1
    return loads


def rebalance_diff(before: HashRing, after: HashRing, keys: Iterable[str]) -> RebalanceDiff:
    """Report which distinct ``keys`` change owner going from ``before`` to ``after``.

    Either ring may be empty; keys on an empty ring have owner ``None``.
    Moves are ordered by key.
    """
    moves: list[KeyMove] = []
    unchanged = 0
    for key in _unique_keys(keys):
        source = before.locate(key) if before.vnodes else None
        target = after.locate(key) if after.vnodes else None
        if source == target:
            unchanged += 1
        else:
            moves.append(KeyMove(key, source, target))
    return RebalanceDiff(moves=tuple(moves), unchanged=unchanged)


def _unique_keys(keys: Iterable[str]) -> list[str]:
    if isinstance(keys, (str, bytes)):
        raise HashRingError("keys must be an iterable of strings, not a single string")
    unique = set()
    for key in keys:
        _check_name(key, "key")
        unique.add(key)
    return sorted(unique)


def _check_name(value: object, field: str) -> None:
    if not isinstance(value, str):
        raise HashRingError(f"{field} must be a string")
    if not value.strip():
        raise HashRingError(f"{field} must be a non-empty string")
