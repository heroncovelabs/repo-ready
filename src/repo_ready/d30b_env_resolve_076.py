"""Resolve layered environment variable templates (variant d30b-076).

Layers are mappings of variable names to template strings. Later layers
override earlier ones, then every value is expanded against the merged set.

Template syntax:

- ``${NAME}`` expands to the resolved value of ``NAME``.
- ``${NAME:-default}`` expands to ``default`` when ``NAME`` is undefined or
  resolves to the empty string. The default is literal text and may not
  contain ``$``, ``{`` or ``}``.
- ``$$`` is a literal ``$``. Any other ``$`` is a malformed template.

Reference cycles raise :class:`CycleError`. References to undefined variables
without a default are collected across all keys and reported together by
:class:`MissingVariableError`. Output is ordered by variable name.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "CycleError",
    "EnvResolveError",
    "MissingReference",
    "MissingVariableError",
    "ResolvedEnv",
    "resolve_env",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_REF_RE = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^${}]*))?\}")


class EnvResolveError(ValueError):
    """Raised when layers or templates are invalid or cannot be resolved."""


@dataclass(frozen=True, order=True)
class MissingReference:
    """A reference from ``key`` to the undefined variable ``name``."""

    key: str
    name: str


class MissingVariableError(EnvResolveError):
    """Raised when templates reference undefined variables without a default."""

    def __init__(self, missing: Sequence[MissingReference]) -> None:
        self.missing = tuple(sorted(missing))
        details = ", ".join(f"{ref.key} -> {ref.name}" for ref in self.missing)
        super().__init__(f"undefined variables referenced: {details}")


class CycleError(EnvResolveError):
    """Raised when variables reference each other in a cycle."""

    def __init__(self, cycle: Sequence[str]) -> None:
        self.cycle = tuple(cycle)
        super().__init__(f"reference cycle: {' -> '.join(self.cycle)}")


@dataclass(frozen=True)
class ResolvedEnv:
    """Fully expanded variables and the index of the layer that defined each."""

    values: dict[str, str]
    sources: dict[str, int]


@dataclass(frozen=True)
class _Ref:
    name: str
    default: str | None


def resolve_env(layers: Sequence[Mapping[str, str]]) -> ResolvedEnv:
    """Merge ``layers`` (later wins) and expand every template value."""
    merged, sources = _merge(layers)
    parsed = {key: _parse(key, template) for key, template in merged.items()}
    deps = {
        key: tuple(dict.fromkeys(p.name for p in parts if isinstance(p, _Ref) and p.name in parsed))
        for key, parts in parsed.items()
    }

    resolved: dict[str, str] = {}
    unresolved: set[str] = set()
    missing: list[MissingReference] = []
    for key in _topological_order(deps):
        pieces: list[str] = []
        for part in parsed[key]:
            if isinstance(part, str):
                pieces.append(part)
            elif part.name in unresolved:
                unresolved.add(key)
            elif part.name in resolved and (resolved[part.name] or part.default is None):
                pieces.append(resolved[part.name])
            elif part.default is not None:
                pieces.append(part.default)
            else:
                missing.append(MissingReference(key, part.name))
                unresolved.add(key)
        if key not in unresolved:
            resolved[key] = "".join(pieces)

    if missing:
        raise MissingVariableError(missing)
    return ResolvedEnv(
        values={key: resolved[key] for key in sorted(resolved)},
        sources={key: sources[key] for key in sorted(sources)},
    )


def _merge(layers: Sequence[Mapping[str, str]]) -> tuple[dict[str, str], dict[str, int]]:
    if not isinstance(layers, (list, tuple)):
        raise TypeError(f"layers must be a list or tuple of mappings, got {type(layers).__name__}")
    merged: dict[str, str] = {}
    sources: dict[str, int] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layer {index}: variable names must be strings, got {key!r}")
            if not _NAME_RE.fullmatch(key):
                raise EnvResolveError(f"layer {index}: invalid variable name {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"layer {index}: value of {key!r} must be a string, got {type(value).__name__}")
            merged[key] = value
            sources[key] = index
    return merged, sources


def _parse(key: str, template: str) -> tuple[str | _Ref, ...]:
    parts: list[str | _Ref] = []
    literal: list[str] = []
    pos = 0
    while (index := template.find("$", pos)) != -1:
        literal.append(template[pos:index])
        if template.startswith("$$", index):
            literal.append("$")
            pos = index + 2
            continue
        match = _REF_RE.match(template, index)
        if match is None:
            raise EnvResolveError(f"malformed template for {key!r} at offset {index}: {template!r}")
        if any(literal):
            parts.append("".join(literal))
        literal = []
        parts.append(_Ref(match["name"], match["default"]))
        pos = match.end()
    literal.append(template[pos:])
    if any(literal):
        parts.append("".join(literal))
    return tuple(parts)


def _topological_order(deps: Mapping[str, tuple[str, ...]]) -> list[str]:
    """Order keys so dependencies come first; raise CycleError on a cycle."""
    order: list[str] = []
    done: set[str] = set()
    for root in sorted(deps):
        if root in done:
            continue
        stack: list[tuple[str, Iterator[str]]] = [(root, iter(deps[root]))]
        on_path = {root}
        while stack:
            node, children = stack[-1]
            for child in children:
                if child in on_path:
                    path = [name for name, _ in stack]
                    raise CycleError(path[path.index(child) :] + [child])
                if child not in done:
                    stack.append((child, iter(deps[child])))
                    on_path.add(child)
                    break
            else:
                stack.pop()
                on_path.discard(node)
                done.add(node)
                order.append(node)
    return order
