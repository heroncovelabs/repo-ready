"""Serialize selected ontology nodes and edges into compact JSON bundles.

``serialize_knowledge_pack`` selects nodes by id, keeps only the edges whose
two endpoints are both selected, and renders a deterministic compact JSON
context bundle: nodes sorted by id, edges sorted by (source, relation,
target), object keys sorted, no insignificant whitespace.  Identical input
always yields byte-identical output, regardless of input ordering.

A node is a mapping with a non-empty string ``id``, a non-empty string
``kind`` and optional ``label`` (string), ``attrs`` (JSON-compatible
mapping) and ``visibility``.  An edge is a mapping with non-empty string
``source``, ``target`` and ``relation``.  Visibility is ``"public repo"`` or
``"private repo"``; nodes from the private repo scope are only accepted when
requested explicitly.  Only the standard library is used.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    "BUNDLE_FORMAT",
    "KnowledgePackError",
    "PRIVATE_REPO",
    "PUBLIC_REPO",
    "select_knowledge_pack",
    "serialize_knowledge_pack",
]

BUNDLE_FORMAT = "Graded knowledge pack v1"
PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
_SCOPES = (PUBLIC_REPO, PRIVATE_REPO)


class KnowledgePackError(ValueError):
    """Raised when nodes, edges or the selection are invalid."""


def _require_text(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise KnowledgePackError(f"{what} must be a non-empty string")
    return value


def _check_json(value: Any, what: str) -> Any:
    """Return a normalized copy of ``value`` or raise if not JSON-compatible."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise KnowledgePackError(f"{what} must not contain NaN or infinity")
        return value
    if isinstance(value, (list, tuple)):
        return [_check_json(v, what) for v in value]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise KnowledgePackError(f"{what} keys must be strings")
            out[key] = _check_json(item, what)
        return out
    raise KnowledgePackError(f"{what} contains a non JSON value")


def _normalize_node(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise KnowledgePackError("node must be a mapping")
    node_id = _require_text(raw.get("id"), "node id")
    out: dict[str, Any] = {
        "id": node_id,
        "kind": _require_text(raw.get("kind"), f"node {node_id!r} kind"),
    }
    label = raw.get("label")
    if label is not None:
        out["label"] = _require_text(label, f"node {node_id!r} label")
    attrs = raw.get("attrs")
    if attrs is not None:
        if not isinstance(attrs, Mapping):
            raise KnowledgePackError(f"node {node_id!r} attrs must be a mapping")
        if attrs:
            out["attrs"] = _check_json(attrs, f"node {node_id!r} attrs")
    visibility = raw.get("visibility", PUBLIC_REPO)
    if visibility not in _SCOPES:
        raise KnowledgePackError(
            f"node {node_id!r} visibility must be one of {list(_SCOPES)}"
        )
    out["visibility"] = visibility
    return out


def _normalize_edge(raw: Any) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        raise KnowledgePackError("edge must be a mapping")
    return {
        "source": _require_text(raw.get("source"), "edge source"),
        "target": _require_text(raw.get("target"), "edge target"),
        "relation": _require_text(raw.get("relation"), "edge relation"),
    }


def select_knowledge_pack(
    nodes: Iterable[Mapping[str, Any]],
    edges: Iterable[Mapping[str, Any]],
    selected_ids: Iterable[str],
    *,
    include_private: bool = False,
) -> dict[str, Any]:
    """Return the bundle as a plain dict (sorted, de-duplicated, validated)."""
    if isinstance(selected_ids, str):
        raise KnowledgePackError("selected_ids must be an iterable of ids")
    wanted = {_require_text(i, "selected id") for i in selected_ids}
    by_id: dict[str, dict[str, Any]] = {}
    for raw in nodes:
        node = _normalize_node(raw)
        if node["id"] in by_id:
            raise KnowledgePackError(f"duplicate node id {node['id']!r}")
        by_id[node["id"]] = node
    edge_list = [_normalize_edge(raw) for raw in edges]
    missing = sorted(wanted - by_id.keys())
    if missing:
        raise KnowledgePackError(f"unknown selected ids: {missing}")
    chosen: dict[str, dict[str, Any]] = {}
    for node_id in sorted(wanted):
        node = by_id[node_id]
        if node["visibility"] == PRIVATE_REPO and not include_private:
            raise KnowledgePackError(
                f"node {node_id!r} belongs to the private repo scope"
            )
        chosen[node_id] = node
    for edge in edge_list:
        for end in (edge["source"], edge["target"]):
            if end not in by_id:
                raise KnowledgePackError(f"edge references unknown node {end!r}")
    kept = {
        (e["source"], e["relation"], e["target"]): e
        for e in edge_list
        if e["source"] in chosen and e["target"] in chosen
    }
    return {
        "format": BUNDLE_FORMAT,
        "scope": PRIVATE_REPO if include_private else PUBLIC_REPO,
        "nodes": [chosen[i] for i in sorted(chosen)],
        "edges": [kept[k] for k in sorted(kept)],
    }


def serialize_knowledge_pack(
    nodes: Iterable[Mapping[str, Any]],
    edges: Iterable[Mapping[str, Any]],
    selected_ids: Iterable[str],
    *,
    include_private: bool = False,
) -> str:
    """Return the deterministic compact JSON text for the selected subgraph."""
    pack = select_knowledge_pack(
        nodes, edges, selected_ids, include_private=include_private
    )
    return json.dumps(
        pack, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
