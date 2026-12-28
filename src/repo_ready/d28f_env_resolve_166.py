"""Resolve layered environment variable templates (variant d28f-166).

``resolve_env`` merges an ordered sequence of layers (later layers override
earlier ones) and expands references inside every merged value:

- ``${NAME}`` expands to the resolved value of ``NAME``;
- ``${NAME:-default}`` expands to ``NAME`` when it is defined and non-empty,
  otherwise to ``default``, which may itself contain references;
- ``$$`` is a literal ``$``; any other ``$`` is kept as-is.

Every value in every layer is parsed up front, so malformed input raises
``EnvResolveError`` even when the value is overridden or never referenced.
Problems with well-formed input are reported instead of raised:

- a reference to an undefined name without a default expands to the empty
  string and is listed in ``missing``;
- reference cycles are listed in ``cycles``; keys in a cycle, and keys that
  depend on one, are left out of ``values`` and listed in ``unresolved``.

Error messages name the layer and key but never echo values, which may hold
secrets.  Every result collection is sorted, so equal inputs always produce an
equal ``Resolution``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised when layers, keys, values, or templates are malformed."""


@dataclass(frozen=True, order=True)
class MissingReference:
    """``key``'s template references the undefined ``name`` without a default."""

    key: str
    name: str


@dataclass(frozen=True)
class Resolution:
    """Outcome of ``resolve_env``.

    ``values`` maps each resolvable key to its expanded value in key order;
    ``missing`` is sorted by key then name; each cycle starts at its smallest
    name and the cycles are sorted; ``unresolved`` is the sorted list of keys
    left out of ``values`` because they are in or depend on a cycle.
    """

    values: dict[str, str]
    missing: tuple[MissingReference, ...]
    cycles: tuple[tuple[str, ...], ...]
    unresolved: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """True when every reference resolved without a diagnostic."""
        return not (self.missing or self.cycles)


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Node, ...] | None


_Node = str | _Ref


def resolve_env(layers: Sequence[Mapping[str, str]]) -> Resolution:
    """Merge ``layers`` in order and expand every template they contain."""
    resolver = _Resolver(_merge(layers))
    for key in sorted(resolver.templates):
        resolver.resolve(key)
    values = {key: value for key, value in sorted(resolver.values.items()) if value is not None}
    return Resolution(
        values=values,
        missing=tuple(sorted(resolver.missing)),
        cycles=tuple(sorted(resolver.cycles)),
        unresolved=tuple(sorted(key for key, value in resolver.values.items() if value is None)),
    )


def _merge(layers: Sequence[Mapping[str, str]]) -> dict[str, tuple[_Node, ...]]:
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, tuple[_Node, ...]] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str) or _NAME_RE.fullmatch(key) is None:
                raise EnvResolveError(f"layer {index}: invalid variable name {key!r}")
            where = f"layer {index} key {key!r}"
            if not isinstance(value, str):
                raise EnvResolveError(f"{where}: value must be a string, got {type(value).__name__}")
            merged[key] = _parse(value, where)
    return merged


def _parse(text: str, where: str) -> tuple[_Node, ...]:
    nodes, _ = _parse_nodes(text, 0, where, nested=False)
    return nodes


def _parse_nodes(text: str, pos: int, where: str, nested: bool) -> tuple[tuple[_Node, ...], int]:
    """Parse from ``pos`` to the end, or to the closing ``}`` when ``nested``."""
    nodes: list[_Node] = []
    literal: list[str] = []
    while pos < len(text) and not (nested and text[pos] == "}"):
        if text.startswith("$$", pos):
            literal.append("$")
            pos += 2
        elif text.startswith("${", pos):
            if literal:
                nodes.append("".join(literal))
                literal = []
            ref, pos = _parse_ref(text, pos, where)
            nodes.append(ref)
        else:
            literal.append(text[pos])
            pos += 1
    if literal:
        nodes.append("".join(literal))
    return tuple(nodes), pos


def _parse_ref(text: str, start: int, where: str) -> tuple[_Ref, int]:
    """Parse the reference beginning with ``${`` at ``start``."""
    match = _NAME_RE.match(text, start + 2)
    if match is not None:
        name, pos = match.group(), match.end()
        if text.startswith("}", pos):
            return _Ref(name, None), pos + 1
        if text.startswith(":-", pos):
            default, pos = _parse_nodes(text, pos + 2, where, nested=True)
            if pos < len(text):
                return _Ref(name, default), pos + 1
    raise EnvResolveError(f"{where}: malformed reference at offset {start}")


class _Resolver:
    """Depth-first expansion; ``None`` marks a key that cannot be resolved."""

    def __init__(self, templates: dict[str, tuple[_Node, ...]]) -> None:
        self.templates = templates
        self.values: dict[str, str | None] = {}
        self.missing: set[MissingReference] = set()
        self.cycles: set[tuple[str, ...]] = set()
        self._stack: list[str] = []

    def resolve(self, key: str) -> str | None:
        if key in self.values:
            return self.values[key]
        if key in self._stack:
            cycle = self._stack[self._stack.index(key) :]
            first = cycle.index(min(cycle))
            self.cycles.add(tuple(cycle[first:] + cycle[:first]))
            return None
        self._stack.append(key)
        value = self._expand(key, self.templates[key])
        self._stack.pop()
        self.values[key] = value
        return value

    def _expand(self, key: str, nodes: tuple[_Node, ...]) -> str | None:
        # Every reference is visited, even after a failure, so all diagnostics are collected.
        parts = [node if isinstance(node, str) else self._lookup(key, node) for node in nodes]
        if any(part is None for part in parts):
            return None
        return "".join(parts)  # type: ignore[arg-type]

    def _lookup(self, key: str, ref: _Ref) -> str | None:
        if ref.name not in self.templates:
            if ref.default is None:
                self.missing.add(MissingReference(key, ref.name))
                return ""
            return self._expand(key, ref.default)
        value = self.resolve(ref.name)
        if value == "" and ref.default is not None:
            return self._expand(key, ref.default)
        return value
