"""Resolve layered environment variable templates (variant d30a-246).

``resolve_env`` merges a sequence of layers (mappings of variable name to
template), later layers overriding earlier ones, and expands every template.
Supported template syntax:

- ``${NAME}`` expands to the resolved value of ``NAME``;
- ``${NAME:-default}`` expands to ``default`` when ``NAME`` is undefined or
  resolves to the empty string; the default may itself contain references;
- ``$$`` is a literal ``$``.

Any other use of ``$``, an unterminated or empty ``${``, an invalid name, or an
unknown operator is malformed and raises ``EnvResolveError``.  Every value in
every layer is validated, including values a later layer overrides.

Every reference to a defined variable, including references inside defaults,
is a dependency, so cycles are detected from the templates alone and reported
as ``A -> B -> A``.  References to undefined variables without a default
expand to the empty string and are reported in ``ResolveResult.missing``; pass
``strict=True`` to raise instead.  Error messages name layers, variables and
offsets but never echo values, which may be secrets.  Results are sorted, so
the same inputs always produce an identical ``ResolveResult``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

_VISITING = 1
_DONE = 2


class EnvResolveError(ValueError):
    """Raised for malformed layers or templates, cycles, and strict-mode misses."""


@dataclass(frozen=True)
class MissingReference:
    """``variable``'s template references the undefined ``reference``."""

    variable: str
    reference: str


@dataclass(frozen=True)
class ResolveResult:
    """Resolved values sorted by name and missing references sorted by
    ``(variable, reference)``."""

    values: tuple[tuple[str, str], ...]
    missing: tuple[MissingReference, ...]

    @property
    def ok(self) -> bool:
        return not self.missing

    def as_dict(self) -> dict[str, str]:
        return dict(self.values)


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Node, ...] | None


_Node = str | _Ref


def resolve_env(layers: Sequence[Mapping[str, str]], *, strict: bool = False) -> ResolveResult:
    """Merge ``layers`` (last wins) and expand every template."""
    if not isinstance(strict, bool):
        raise EnvResolveError("strict must be a bool")
    templates = _merge_layers(layers)
    graph = {name: _dependencies(nodes, templates) for name, nodes in templates.items()}
    resolved: dict[str, str] = {}
    missing: set[MissingReference] = set()
    for name in _resolution_order(graph):
        resolved[name] = _render(templates[name], name, resolved, missing)
    ordered_missing = tuple(sorted(missing, key=lambda m: (m.variable, m.reference)))
    if strict and ordered_missing:
        details = ", ".join(f"{m.variable} references {m.reference}" for m in ordered_missing)
        raise EnvResolveError(f"undefined variables: {details}")
    return ResolveResult(tuple(sorted(resolved.items())), ordered_missing)


def _merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, tuple[_Node, ...]]:
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, tuple[_Node, ...]] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping")
        for name, template in layer.items():
            if not isinstance(name, str) or not _NAME.fullmatch(name):
                raise EnvResolveError(f"layer {index}: invalid variable name {name!r}")
            if not isinstance(template, str):
                raise EnvResolveError(f"layer {index} variable {name}: value must be a string")
            try:
                merged[name] = _parse_template(template)
            except EnvResolveError as exc:
                raise EnvResolveError(f"layer {index} variable {name}: {exc}") from None
    return merged


def _parse_template(text: str) -> tuple[_Node, ...]:
    nodes, _ = _parse_nodes(text, 0, opened_at=None)
    return nodes


def _parse_nodes(text: str, pos: int, opened_at: int | None) -> tuple[tuple[_Node, ...], int]:
    """Parse from ``pos`` to the end, or up to the ``}`` closing ``opened_at``."""
    nodes: list[_Node] = []
    literal: list[str] = []
    while pos < len(text):
        char = text[pos]
        if char == "}" and opened_at is not None:
            break
        if char != "$":
            literal.append(char)
            pos += 1
            continue
        follower = text[pos + 1 : pos + 2]
        if follower == "$":
            literal.append("$")
            pos += 2
            continue
        if follower != "{":
            raise EnvResolveError(f"bare '$' at offset {pos} (use '$$' for a literal '$')")
        if literal:
            nodes.append("".join(literal))
            literal = []
        ref, pos = _parse_ref(text, pos)
        nodes.append(ref)
    else:
        if opened_at is not None:
            raise EnvResolveError(f"unterminated '${{' at offset {opened_at}")
    if literal:
        nodes.append("".join(literal))
    return tuple(nodes), pos


def _parse_ref(text: str, start: int) -> tuple[_Ref, int]:
    """Parse the reference whose ``${`` begins at ``start``; return it and the
    offset just past its closing ``}``."""
    pos = start + 2
    if pos >= len(text):
        raise EnvResolveError(f"unterminated '${{' at offset {start}")
    match = _NAME.match(text, pos)
    if match is None:
        raise EnvResolveError(f"invalid variable name in reference at offset {start}")
    pos = match.end()
    if pos >= len(text):
        raise EnvResolveError(f"unterminated '${{' at offset {start}")
    if text[pos] == "}":
        return _Ref(match.group(), None), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse_nodes(text, pos + 2, opened_at=start)
        return _Ref(match.group(), default), pos + 1
    raise EnvResolveError(f"malformed reference at offset {start} (expected '}}' or ':-')")


def _dependencies(nodes: tuple[_Node, ...], defined: Mapping[str, object]) -> tuple[str, ...]:
    found: set[str] = set()
    pending = list(nodes)
    while pending:
        node = pending.pop()
        if isinstance(node, _Ref):
            if node.name in defined:
                found.add(node.name)
            if node.default is not None:
                pending.extend(node.default)
    return tuple(sorted(found))


def _resolution_order(graph: Mapping[str, tuple[str, ...]]) -> list[str]:
    """Return names with dependencies first; raise on the first cycle found."""
    order: list[str] = []
    state: dict[str, int] = {}
    for root in sorted(graph):
        if root in state:
            continue
        state[root] = _VISITING
        path = [root]
        pending = [iter(graph[root])]
        while pending:
            for dep in pending[-1]:
                if dep not in state:
                    state[dep] = _VISITING
                    path.append(dep)
                    pending.append(iter(graph[dep]))
                    break
                if state[dep] == _VISITING:
                    cycle = path[path.index(dep) :] + [dep]
                    raise EnvResolveError("reference cycle: " + " -> ".join(cycle))
            else:
                done = path.pop()
                pending.pop()
                state[done] = _DONE
                order.append(done)
    return order


def _render(
    nodes: tuple[_Node, ...],
    owner: str,
    resolved: Mapping[str, str],
    missing: set[MissingReference],
) -> str:
    parts: list[str] = []
    for node in nodes:
        if isinstance(node, str):
            parts.append(node)
            continue
        value = resolved.get(node.name, "")
        if not value and node.default is not None:
            value = _render(node.default, owner, resolved, missing)
        elif node.name not in resolved:
            missing.add(MissingReference(owner, node.name))
        parts.append(value)
    return "".join(parts)
