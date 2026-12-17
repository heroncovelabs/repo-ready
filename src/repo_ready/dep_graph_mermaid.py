"""Deterministic Mermaid flowchart rendering for dependency graphs.

``render_mermaid_graph`` turns ``(dependent, dependency)`` edges into Mermaid
``flowchart`` syntax.  Node names are mapped to sanitized, collision-free
Mermaid identifiers and shown as escaped labels.  Dependency cycles are found
with an iterative Tarjan strongly-connected-components pass, styled with a
``cycle`` class and listed as trailing ``%%`` comments, so the output stays
valid Mermaid.  Output depends only on the set of edges, never on input order.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

DIRECTIONS = frozenset({"TB", "TD", "BT", "LR", "RL"})

_INDENT = "    "
_UNSAFE_ID_CHARS = re.compile(r"[^A-Za-z0-9_]")
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]+")
_LABEL_ESCAPES = {"#": "#35;", '"': "#quot;", "<": "#lt;", ">": "#gt;"}
_RESERVED_IDS = frozenset({"end", "graph", "flowchart", "subgraph", "class", "classdef", "style"})

_CYCLE_CLASS = "classDef cycle stroke:#d62728,stroke-width:2px;"
_HIGHLIGHT_CLASS = "classDef highlight fill:#ffe08a,stroke:#b8860b,stroke-width:2px;"


def render_mermaid_graph(
    edges: Sequence[tuple[str, str]],
    *,
    direction: str = "LR",
    highlight_nodes: Sequence[str] = (),
) -> str:
    """Render ``edges`` as a Mermaid flowchart followed by a cycle list.

    Each edge is a ``(source, target)`` pair of non-blank strings; names are
    stripped of surrounding whitespace and duplicate edges are collapsed.
    ``direction`` must be one of ``TB``, ``TD``, ``BT``, ``LR`` or ``RL``.
    ``highlight_nodes`` names nodes to style with the ``highlight`` class;
    names that do not occur in ``edges`` are ignored.

    Nodes in a dependency cycle (a strongly connected component with more
    than one node, or a self-loop) get the ``cycle`` class.  The output ends
    with ``%% cycles: none`` or ``%% cycles: N`` followed by one
    ``%% cycle K: a, b, ...`` comment per cycle, members sorted by name.

    Raises ``ValueError`` for an unknown direction or a blank node name and
    ``TypeError`` for malformed edges or highlight names.  Error messages
    name positions and types only, never the offending values.
    """
    if not isinstance(direction, str) or direction.upper() not in DIRECTIONS:
        raise ValueError(f"direction must be one of {', '.join(sorted(DIRECTIONS))}")
    edge_set = _normalize_edges(edges)
    highlights = _normalize_highlights(highlight_nodes)

    adjacency: dict[str, set[str]] = {}
    for source, target in edge_set:
        adjacency.setdefault(source, set()).add(target)
        adjacency.setdefault(target, set())
    nodes = sorted(adjacency)
    ids = _assign_ids(nodes)
    cycles = _find_cycles(adjacency)

    lines = [f"flowchart {direction.upper()}"]
    lines.extend(f'{_INDENT}{ids[name]}["{_escape_label(name)}"]' for name in nodes)
    lines.extend(f"{_INDENT}{ids[source]} --> {ids[target]}" for source, target in sorted(edge_set))

    cyclic = sorted({name for cycle in cycles for name in cycle})
    if cyclic:
        lines.append(_INDENT + _CYCLE_CLASS)
        lines.append(f"{_INDENT}class {','.join(ids[name] for name in cyclic)} cycle;")
    highlighted = [name for name in nodes if name in highlights]
    if highlighted:
        lines.append(_INDENT + _HIGHLIGHT_CLASS)
        lines.append(f"{_INDENT}class {','.join(ids[name] for name in highlighted)} highlight;")

    if not cycles:
        lines.append(f"{_INDENT}%% cycles: none")
    else:
        lines.append(f"{_INDENT}%% cycles: {len(cycles)}")
        for number, cycle in enumerate(cycles, start=1):
            members = ", ".join(_escape_label(name) for name in cycle)
            lines.append(f"{_INDENT}%% cycle {number}: {members}")
    return "\n".join(lines) + "\n"


def _normalize_edges(edges: Sequence[tuple[str, str]]) -> set[tuple[str, str]]:
    """Validate ``edges`` and return the set of stripped ``(source, target)`` pairs."""
    if isinstance(edges, (str, bytes)) or not isinstance(edges, Sequence):
        raise TypeError("edges must be a sequence of (source, target) pairs")
    result: set[tuple[str, str]] = set()
    for index, edge in enumerate(edges):
        if isinstance(edge, (str, bytes)) or not isinstance(edge, Sequence) or len(edge) != 2:
            raise TypeError(f"edge {index} must be a (source, target) pair")
        source, target = edge
        result.add((_clean_name(source, f"edge {index} source"), _clean_name(target, f"edge {index} target")))
    return result


def _normalize_highlights(highlight_nodes: Sequence[str]) -> set[str]:
    """Validate ``highlight_nodes`` and return the set of stripped names."""
    if isinstance(highlight_nodes, (str, bytes)) or not isinstance(highlight_nodes, Sequence):
        raise TypeError("highlight_nodes must be a sequence of node names")
    return {_clean_name(name, f"highlight node {index}") for index, name in enumerate(highlight_nodes)}


def _clean_name(name: object, where: str) -> str:
    """Return ``name`` stripped of surrounding whitespace, rejecting non-strings and blanks."""
    if not isinstance(name, str):
        raise TypeError(f"{where} must be str, not {type(name).__name__}")
    cleaned = name.strip()
    if not cleaned:
        raise ValueError(f"{where} must not be blank")
    return cleaned


def _assign_ids(nodes: Sequence[str]) -> dict[str, str]:
    """Map sorted node names to unique Mermaid-safe identifiers.

    Unsafe characters become ``_``; identifiers that are empty, start with a
    non-letter or clash with a Mermaid keyword get an ``n_`` prefix.
    Collisions are resolved with ``_2``, ``_3``, ... suffixes in name order.
    """
    ids: dict[str, str] = {}
    used: set[str] = set()
    for name in nodes:
        base = _UNSAFE_ID_CHARS.sub("_", name)
        if not base[:1].isalpha() or base.lower() in _RESERVED_IDS:
            base = f"n_{base}"
        candidate, suffix = base, 2
        while candidate in used:
            candidate, suffix = f"{base}_{suffix}", suffix + 1
        used.add(candidate)
        ids[name] = candidate
    return ids


def _escape_label(name: str) -> str:
    """Escape ``name`` for a quoted Mermaid label, collapsing control characters."""
    text = _CONTROL_CHARS.sub(" ", name)
    return "".join(_LABEL_ESCAPES.get(char, char) for char in text)


def _find_cycles(adjacency: Mapping[str, set[str]]) -> list[list[str]]:
    """Return dependency cycles as sorted member lists, ordered by first member.

    Uses an iterative Tarjan SCC traversal (no recursion limit on deep
    graphs).  A component is a cycle when it has several nodes or a self-loop.
    """
    index_of: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    for root in sorted(adjacency):
        if root in index_of:
            continue
        work: list[tuple[str, list[str]]] = []

        def visit(node: str) -> None:
            index_of[node] = lowlink[node] = len(index_of)
            stack.append(node)
            on_stack.add(node)
            work.append((node, sorted(adjacency[node], reverse=True)))

        visit(root)
        while work:
            node, pending = work[-1]
            if pending:
                child = pending.pop()
                if child not in index_of:
                    visit(child)
                elif child in on_stack:
                    lowlink[node] = min(lowlink[node], index_of[child])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index_of[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1 or node in adjacency[node]:
                    cycles.append(sorted(component))
    return sorted(cycles)
