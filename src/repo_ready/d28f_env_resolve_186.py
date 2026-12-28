"""Resolve layered environment variable templates (variant d28f-186).

``resolve_env`` merges a sequence of layers (later layers override earlier
ones) and expands references inside every value:

- ``${NAME}`` is replaced by the resolved value of ``NAME``;
- ``${NAME:-default}`` uses ``default`` when ``NAME`` is undefined or resolves
  to the empty string.  The default may itself contain references and is only
  expanded when it is actually used;
- ``$$`` is a literal ``$``; any other ``$`` not followed by ``{`` is literal.

Variables that reference an undefined name without a default, or that take
part in (or depend on) a reference cycle, cannot be resolved.  They are left
out of ``EnvResolution.values`` and reported through ``missing``, ``cycles``
and ``unresolved`` instead of raising, so callers see every problem at once.
All result collections are sorted so identical inputs give identical results.

Structurally invalid input (non-mapping layers, non-string values, invalid
names, malformed templates) raises ``EnvResolveError``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for invalid layers, variable names, values or templates."""


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Node, ...] | None


_Node = str | _Ref


@dataclass(frozen=True)
class MissingReference:
    """``variable`` references ``reference``, which is undefined and has no default."""

    variable: str
    reference: str


@dataclass(frozen=True)
class EnvResolution:
    """Outcome of resolving a set of layers.

    ``values`` maps every successfully resolved name to its expanded value, in
    name order.  ``missing`` is sorted by ``(variable, reference)``; each cycle
    in ``cycles`` starts at its smallest name and follows reference order, and
    the cycles themselves are sorted.  ``unresolved`` lists, sorted, every
    defined name that could not be resolved for either reason.
    """

    values: dict[str, str]
    missing: tuple[MissingReference, ...]
    cycles: tuple[tuple[str, ...], ...]
    unresolved: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.unresolved


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Merge ``layers`` so later layers win, returning raw values in name order."""
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} is not a mapping")
        for name, value in layer.items():
            if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
                raise EnvResolveError(f"layer {index} has invalid variable name {name!r}")
            if not isinstance(value, str):
                raise EnvResolveError(f"layer {index} value for {name} is not a string")
            merged[name] = value
    return dict(sorted(merged.items()))


def resolve_env(layers: Sequence[Mapping[str, str]]) -> EnvResolution:
    """Merge ``layers`` and expand every template; see the module docstring."""
    merged = merge_layers(layers)
    templates = {name: _parse_template(name, value) for name, value in merged.items()}
    return _Resolver(templates).run()


def _parse_template(variable: str, text: str) -> tuple[_Node, ...]:
    nodes, _ = _parse_nodes(variable, text, 0, nested=False)
    return nodes


def _parse_nodes(
    variable: str, text: str, pos: int, *, nested: bool
) -> tuple[tuple[_Node, ...], int]:
    nodes: list[_Node] = []
    literal: list[str] = []

    def flush() -> None:
        if literal:
            nodes.append("".join(literal))
            literal.clear()

    while pos < len(text):
        char = text[pos]
        if char == "$" and text.startswith("$$", pos):
            literal.append("$")
            pos += 2
            continue
        if char == "$" and text.startswith("${", pos):
            flush()
            ref, pos = _parse_ref(variable, text, pos + 2)
            nodes.append(ref)
            continue
        if char == "}" and nested:
            flush()
            return tuple(nodes), pos
        literal.append(char)
        pos += 1
    if nested:
        raise _template_error(variable, pos, "unterminated '${'")
    flush()
    return tuple(nodes), pos


def _parse_ref(variable: str, text: str, pos: int) -> tuple[_Ref, int]:
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise _template_error(variable, pos, "expected variable name")
    name, pos = match.group(), match.end()
    if text.startswith("}", pos):
        return _Ref(name, None), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse_nodes(variable, text, pos + 2, nested=True)
        return _Ref(name, default), pos + 1
    if pos >= len(text):
        raise _template_error(variable, pos, "unterminated '${'")
    raise _template_error(variable, pos, f"unexpected {text[pos]!r}")


def _template_error(variable: str, pos: int, reason: str) -> EnvResolveError:
    return EnvResolveError(f"malformed template in {variable} at offset {pos}: {reason}")


class _Resolver:
    def __init__(self, templates: dict[str, tuple[_Node, ...]]) -> None:
        self._templates = templates
        self._done: dict[str, str | None] = {}
        self._stack: list[str] = []
        self._missing: set[MissingReference] = set()
        self._cycles: set[tuple[str, ...]] = set()

    def run(self) -> EnvResolution:
        for name in self._templates:
            self._resolve(name)
        values: dict[str, str] = {}
        unresolved: list[str] = []
        for name in self._templates:
            value = self._done[name]
            if value is None:
                unresolved.append(name)
            else:
                values[name] = value
        return EnvResolution(
            values=values,
            missing=tuple(sorted(self._missing, key=lambda m: (m.variable, m.reference))),
            cycles=tuple(sorted(self._cycles)),
            unresolved=tuple(unresolved),
        )

    def _resolve(self, name: str) -> str | None:
        if name in self._done:
            return self._done[name]
        if name in self._stack:
            cycle = self._stack[self._stack.index(name) :]
            start = cycle.index(min(cycle))
            self._cycles.add(tuple(cycle[start:] + cycle[:start]))
            return None
        self._stack.append(name)
        value = self._expand(name, self._templates[name])
        self._stack.pop()
        self._done[name] = value
        return value

    def _expand(self, variable: str, nodes: tuple[_Node, ...]) -> str | None:
        parts: list[str] = []
        failed = False
        for node in nodes:
            part = node if isinstance(node, str) else self._expand_ref(variable, node)
            if part is None:
                failed = True
            else:
                parts.append(part)
        return None if failed else "".join(parts)

    def _expand_ref(self, variable: str, ref: _Ref) -> str | None:
        if ref.name in self._templates:
            value = self._resolve(ref.name)
            if value is None or value or ref.default is None:
                return value
        elif ref.default is None:
            self._missing.add(MissingReference(variable, ref.name))
            return None
        return self._expand(variable, ref.default)
