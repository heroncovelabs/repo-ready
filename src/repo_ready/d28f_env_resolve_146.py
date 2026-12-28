"""Resolve layered environment variable templates (variant d28f-146).

``resolve_layers`` merges a sequence of mappings, later layers overriding
earlier ones, then expands references in every merged value against the
merged environment.  Supported template syntax:

- ``${NAME}`` expands to the resolved value of ``NAME``;
- ``${NAME:-default}`` expands to ``default`` when ``NAME`` is undefined or
  resolves to the empty string (the default is literal text);
- ``$$`` is a literal ``$``; a ``$`` not followed by ``{`` or ``$`` is kept.

Names must match ``[A-Za-z_][A-Za-z0-9_]*``.  References to undefined names
without a default are reported as ``MissingReference`` diagnostics, and
reference cycles are reported as tuples of names.  Any key that is part of a
cycle, has a missing reference, or depends on such a key is left out of the
resolved values and listed in ``unresolved``.  Every result is sorted, so the
same inputs always produce an identical ``ResolveResult``.

Malformed input raises ``EnvResolveError``; messages name the layer, key and
offset involved but never include values, which may hold secrets.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for malformed layers, keys, values or templates."""


@dataclass(frozen=True)
class MissingReference:
    """``key`` references ``name``, which is undefined and has no default."""

    key: str
    name: str


@dataclass(frozen=True)
class ResolveResult:
    """Outcome of resolving the merged layers.

    ``values`` holds every successfully resolved key in sorted order;
    ``missing`` is sorted by ``(key, name)``; each cycle starts at its
    smallest name and ``cycles`` is sorted; ``unresolved`` is sorted.
    """

    values: dict[str, str]
    missing: tuple[MissingReference, ...]
    cycles: tuple[tuple[str, ...], ...]
    unresolved: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.unresolved

    def require(self) -> dict[str, str]:
        """Return ``values``, raising ``EnvResolveError`` if anything failed."""
        if self.ok:
            return dict(self.values)
        problems = [f"{m.key} -> missing {m.name}" for m in self.missing]
        problems += ["cycle " + " -> ".join(cycle + cycle[:1]) for cycle in self.cycles]
        raise EnvResolveError("unresolved environment: " + "; ".join(problems))


@dataclass(frozen=True)
class _Ref:
    name: str
    default: str | None


_Part = str | _Ref


def _parse(template: str, where: str) -> tuple[_Part, ...]:
    parts: list[_Part] = []
    literal: list[str] = []
    i = 0
    while i < len(template):
        char = template[i]
        following = template[i + 1 : i + 2]
        if char != "$" or following not in ("$", "{"):
            literal.append(char)
            i += 1
            continue
        if following == "$":
            literal.append("$")
            i += 2
            continue
        end = template.find("}", i + 2)
        if end == -1:
            raise EnvResolveError(f"{where}: unterminated reference at offset {i}")
        name, sep, default = template[i + 2 : end].partition(":-")
        if not _NAME_RE.fullmatch(name):
            raise EnvResolveError(f"{where}: invalid reference at offset {i}")
        if "${" in default:
            raise EnvResolveError(f"{where}: nested reference in default at offset {i}")
        if literal:
            parts.append("".join(literal))
            literal = []
        parts.append(_Ref(name, default if sep else None))
        i = end + 1
    if literal:
        parts.append("".join(literal))
    return tuple(parts)


def _merge(layers: Sequence[Mapping[str, str]]) -> dict[str, tuple[_Part, ...]]:
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, tuple[_Part, ...]] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} is not a mapping")
        for key, value in layer.items():
            if not isinstance(key, str) or not _NAME_RE.fullmatch(key):
                raise EnvResolveError(f"layer {index}: invalid key {key!r}")
            if not isinstance(value, str):
                raise EnvResolveError(f"layer {index} key {key!r}: value must be a string")
            merged[key] = _parse(value, f"layer {index} key {key!r}")
    return merged


def _canonical_cycle(path: list[str]) -> tuple[str, ...]:
    start = path.index(min(path))
    return tuple(path[start:] + path[:start])


def _walk(graph: dict[str, tuple[str, ...]]) -> tuple[list[str], set[tuple[str, ...]]]:
    """Iterative DFS returning a dependencies-first order and all back-edge cycles."""
    order: list[str] = []
    cycles: set[tuple[str, ...]] = set()
    finished: set[str] = set()
    for root in sorted(graph):
        if root in finished:
            continue
        path = [root]
        stack = [iter(graph[root])]
        while stack:
            dep = next(stack[-1], None)
            if dep is None:
                stack.pop()
                finished.add(path[-1])
                order.append(path.pop())
            elif dep in path:
                cycles.add(_canonical_cycle(path[path.index(dep) :]))
            elif dep not in finished:
                path.append(dep)
                stack.append(iter(graph[dep]))
    return order, cycles


def resolve_layers(layers: Sequence[Mapping[str, str]]) -> ResolveResult:
    """Merge ``layers`` (later wins) and expand every ``${...}`` reference."""
    merged = _merge(layers)
    graph = {
        key: tuple(sorted({p.name for p in parts if isinstance(p, _Ref) and p.name in merged}))
        for key, parts in merged.items()
    }
    order, cycles = _walk(graph)
    missing = sorted(
        {
            MissingReference(key, part.name)
            for key, parts in merged.items()
            for part in parts
            if isinstance(part, _Ref) and part.name not in merged and part.default is None
        },
        key=lambda m: (m.key, m.name),
    )
    failed = {name for cycle in cycles for name in cycle} | {m.key for m in missing}
    resolved: dict[str, str] = {}
    for key in order:
        if key in failed or any(dep in failed for dep in graph[key]):
            failed.add(key)
            continue
        pieces = []
        for part in merged[key]:
            if isinstance(part, str):
                pieces.append(part)
            else:
                value = resolved.get(part.name, "")
                pieces.append(part.default if not value and part.default is not None else value)
        resolved[key] = "".join(pieces)
    return ResolveResult(
        values=dict(sorted(resolved.items())),
        missing=tuple(missing),
        cycles=tuple(sorted(cycles)),
        unresolved=tuple(sorted(failed)),
    )
