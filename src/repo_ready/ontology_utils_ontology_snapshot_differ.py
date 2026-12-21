"""Diff two ontology graph snapshots into added, modified and retired parts.

Pure standard library.  :func:`diffOntologySnapshots` compares an ontology
graph snapshot taken ``before`` a change with one taken ``after`` it, for
example the graph a public repo publishes against the one a private repo is
preparing, and returns an :class:`OntologySnapshotDiff`.

A snapshot is a mapping, as returned by :func:`json.loads`, or the JSON text
itself, with two optional arrays::

    {
        "nodes": [{"id": "Graded", "label": "Graded job"}],
        "edges": [{"source": "Graded", "relation": "is_a", "target": "Job"}]
    }

Nodes are identified by their non-empty string ``id``; edges by their
``(source, relation, target)`` triple, whose parts are non-empty strings and
whose endpoints must be nodes of the same snapshot.  Every other key of a
node or edge is an attribute.

``added``
    A node or edge present ``after`` and not ``before``.
``retired``
    A node or edge present ``before`` and not ``after``.
``modified``
    A node or edge present in both whose attributes differ.  Adding,
    removing or changing the value of an attribute is a modification.

Every part of the result is sorted (nodes by id, edges by triple, attribute
names alphabetically), so it depends only on the snapshots' contents and not
on the order of their arrays.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "EDGE_KEYS",
    "NODE_KEY",
    "EdgeChange",
    "EdgeKey",
    "NodeChange",
    "OntologySnapshotDiff",
    "diffOntologySnapshots",
]

#: Key that identifies a node.
NODE_KEY = "id"
#: Keys that together identify an edge, in triple order.
EDGE_KEYS = ("source", "relation", "target")

#: An edge's ``(source, relation, target)`` triple.
EdgeKey = tuple[str, str, str]

_MISSING = object()


@dataclass(frozen=True)
class NodeChange:
    """A node present in both snapshots whose attributes differ.

    ``changed_attributes`` lists the attribute names that were added, removed
    or given a new value; ``before`` and ``after`` hold all attributes.
    """

    node_id: str
    changed_attributes: tuple[str, ...]
    before: Mapping[str, Any]
    after: Mapping[str, Any]

    def to_dict(self) -> dict[str, object]:
        return {
            "node_id": self.node_id,
            "changed_attributes": list(self.changed_attributes),
            "before": dict(self.before),
            "after": dict(self.after),
        }


@dataclass(frozen=True)
class EdgeChange:
    """An edge present in both snapshots whose attributes differ.

    ``changed_attributes`` lists the attribute names that were added, removed
    or given a new value; ``before`` and ``after`` hold all attributes.
    """

    edge: EdgeKey
    changed_attributes: tuple[str, ...]
    before: Mapping[str, Any]
    after: Mapping[str, Any]

    def to_dict(self) -> dict[str, object]:
        return {
            "edge": list(self.edge),
            "changed_attributes": list(self.changed_attributes),
            "before": dict(self.before),
            "after": dict(self.after),
        }


@dataclass(frozen=True)
class OntologySnapshotDiff:
    """Added, modified and retired nodes and edges between two snapshots."""

    added_nodes: tuple[str, ...]
    modified_nodes: tuple[NodeChange, ...]
    retired_nodes: tuple[str, ...]
    added_edges: tuple[EdgeKey, ...]
    modified_edges: tuple[EdgeChange, ...]
    retired_edges: tuple[EdgeKey, ...]

    @property
    def is_empty(self) -> bool:
        """Whether the two snapshots describe the same graph."""
        return not (
            self.added_nodes
            or self.modified_nodes
            or self.retired_nodes
            or self.added_edges
            or self.modified_edges
            or self.retired_edges
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "added_nodes": list(self.added_nodes),
            "modified_nodes": [change.to_dict() for change in self.modified_nodes],
            "retired_nodes": list(self.retired_nodes),
            "added_edges": [list(edge) for edge in self.added_edges],
            "modified_edges": [change.to_dict() for change in self.modified_edges],
            "retired_edges": [list(edge) for edge in self.retired_edges],
        }


def _load(snapshot: object, label: str) -> Mapping:
    if isinstance(snapshot, (str, bytes, bytearray)):
        try:
            snapshot = json.loads(snapshot)
        except ValueError as error:
            raise ValueError(f"{label} is not valid JSON: {error}") from None
    if not isinstance(snapshot, Mapping):
        raise TypeError(f"{label} must be a JSON object, got {type(snapshot).__name__}")
    return snapshot


def _entries(snapshot: Mapping, field: str, label: str) -> list[Mapping]:
    entries = snapshot.get(field)
    if entries is None:
        return []
    if not isinstance(entries, list):
        raise ValueError(f"{label}: {field!r} must be an array")
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError(f"{label}: each of {field!r} must be an object, got {entry!r}")
    return entries


def _identifier(entry: Mapping, key: str, label: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label}: {key!r} must be a non-empty string in {dict(entry)!r}")
    return value


def _attributes(entry: Mapping, keys: tuple[str, ...]) -> dict[str, Any]:
    return {name: value for name, value in entry.items() if name not in keys}


def _nodes(snapshot: Mapping, label: str) -> dict[str, dict[str, Any]]:
    """Map each node id of ``snapshot`` to its attributes."""
    nodes: dict[str, dict[str, Any]] = {}
    for entry in _entries(snapshot, "nodes", label):
        node_id = _identifier(entry, NODE_KEY, label)
        if node_id in nodes:
            raise ValueError(f"{label}: duplicate node {node_id!r}")
        nodes[node_id] = _attributes(entry, (NODE_KEY,))
    return nodes


def _edges(
    snapshot: Mapping, nodes: Mapping[str, object], label: str
) -> dict[EdgeKey, dict[str, Any]]:
    """Map each edge triple of ``snapshot`` to its attributes."""
    edges: dict[EdgeKey, dict[str, Any]] = {}
    for entry in _entries(snapshot, "edges", label):
        source, relation, target = (_identifier(entry, key, label) for key in EDGE_KEYS)
        for endpoint in (source, target):
            if endpoint not in nodes:
                raise ValueError(f"{label}: edge endpoint {endpoint!r} is not a node")
        edge = (source, relation, target)
        if edge in edges:
            raise ValueError(f"{label}: duplicate edge {edge!r}")
        edges[edge] = _attributes(entry, EDGE_KEYS)
    return edges


def _changed_attributes(before: Mapping[str, Any], after: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(
        name
        for name in sorted(before.keys() | after.keys())
        if before.get(name, _MISSING) != after.get(name, _MISSING)
    )


def diffOntologySnapshots(before: object, after: object) -> OntologySnapshotDiff:
    """Return the nodes and edges added, modified and retired from ``before`` to ``after``.

    Args:
        before: The earlier snapshot, as a mapping or JSON text.
        after: The later snapshot, as a mapping or JSON text.

    Returns:
        The differences, each sorted by node id or edge triple.

    Raises:
        TypeError: When a snapshot is not a JSON object.
        ValueError: When a snapshot is not valid JSON, ``nodes`` or ``edges``
            is not an array of objects, an id or triple part is not a
            non-empty string, a node or edge is duplicated, or an edge
            endpoint is not a node of the same snapshot.
    """
    old_snapshot = _load(before, "before")
    new_snapshot = _load(after, "after")
    old_nodes = _nodes(old_snapshot, "before")
    new_nodes = _nodes(new_snapshot, "after")
    old_edges = _edges(old_snapshot, old_nodes, "before")
    new_edges = _edges(new_snapshot, new_nodes, "after")

    modified_nodes = []
    for node_id in sorted(old_nodes.keys() & new_nodes.keys()):
        changed = _changed_attributes(old_nodes[node_id], new_nodes[node_id])
        if changed:
            modified_nodes.append(
                NodeChange(node_id, changed, old_nodes[node_id], new_nodes[node_id])
            )

    modified_edges = []
    for edge in sorted(old_edges.keys() & new_edges.keys()):
        changed = _changed_attributes(old_edges[edge], new_edges[edge])
        if changed:
            modified_edges.append(EdgeChange(edge, changed, old_edges[edge], new_edges[edge]))

    return OntologySnapshotDiff(
        added_nodes=tuple(sorted(new_nodes.keys() - old_nodes.keys())),
        modified_nodes=tuple(modified_nodes),
        retired_nodes=tuple(sorted(old_nodes.keys() - new_nodes.keys())),
        added_edges=tuple(sorted(new_edges.keys() - old_edges.keys())),
        modified_edges=tuple(modified_edges),
        retired_edges=tuple(sorted(old_edges.keys() - new_edges.keys())),
    )
