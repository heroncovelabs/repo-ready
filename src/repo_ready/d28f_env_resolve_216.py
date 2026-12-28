"""Resolve layered environment variable templates (variant d28f-216).

``resolve_env`` merges a sequence of ``{NAME: template}`` layers (later layers
override earlier ones) and expands every template.  The supported syntax is:

- ``${NAME}`` expands to the resolved value of ``NAME``;
- ``${NAME:-default}`` expands to ``default`` when ``NAME`` is undefined or
  resolves to the empty string (shell semantics).  The default is only expanded
  when it is used and may itself contain references, e.g. ``${A:-${B}}``;
- ``$$`` is a literal ``$``; any other ``$`` is kept verbatim.

Malformed templates and invalid inputs raise immediately.  Unresolvable
variables do not: references to undefined names without a default are reported
as :class:`MissingReference` diagnostics, reference cycles are reported as
tuples of names, and every variable that depends on either is listed as
unresolved.  All output is sorted so results are deterministic.  Only the
standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for malformed layers or templates."""


@dataclass(frozen=True)
class MissingReference:
    """``name`` is referenced by ``referenced_by`` but defined in no layer."""

    name: str
    referenced_by: str


@dataclass(frozen=True)
class EnvResolution:
    """Sorted result of :func:`resolve_env`.

    ``values`` maps every successfully resolved name to its expanded value.
    ``unresolved`` lists names that could not be expanded because they hit a
    missing reference or a cycle (directly or through another variable).
    ``cycles`` holds each reference cycle once, rotated to start at its
    smallest name.
    """

    values: Mapping[str, str]
    unresolved: tuple[str, ...]
    missing: tuple[MissingReference, ...]
    cycles: tuple[tuple[str, ...], ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when every variable resolved."""
        return not self.unresolved

    def diagnostics(self) -> tuple[str, ...]:
        """Return one human-readable line per missing reference and cycle."""
        lines = [f"missing variable {ref.name!r} referenced by {ref.referenced_by!r}" for ref in self.missing]
        lines.extend("reference cycle: " + " -> ".join((*cycle, cycle[0])) for cycle in self.cycles)
        return tuple(lines)


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Node, ...] | None


_Node = str | _Ref


def resolve_env(layers: Sequence[Mapping[str, str]]) -> EnvResolution:
    """Merge ``layers`` (later wins) and expand every template.

    Raises :class:`TypeError` when ``layers`` is not a list or tuple of
    mappings of strings, and :class:`EnvResolveError` for invalid variable
    names or malformed templates.
    """
    merged = _merge_layers(layers)
    templates = {name: _parse_template(name, text) for name, text in merged.items()}
    return _Resolver(templates).run()


def _merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    if not isinstance(layers, (list, tuple)):
        raise TypeError(f"layers must be a list or tuple of mappings, got {type(layers).__name__}")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for name, value in layer.items():
            if not isinstance(name, str):
                raise TypeError(f"layer {index} has a non-string key {name!r}")
            if not _NAME_RE.fullmatch(name):
                raise EnvResolveError(f"layer {index} has an invalid variable name {name!r}")
            if not isinstance(value, str):
                raise TypeError(f"layer {index} value for {name!r} must be a string, got {type(value).__name__}")
            merged[name] = value
    return merged


def _parse_template(owner: str, text: str) -> tuple[_Node, ...]:
    nodes, _ = _parse_nodes(owner, text, 0, nested=False)
    return nodes


def _parse_nodes(owner: str, text: str, pos: int, *, nested: bool) -> tuple[tuple[_Node, ...], int]:
    """Parse ``text`` from ``pos``; a nested parse stops after the closing ``}``."""
    nodes: list[_Node] = []
    literal: list[str] = []

    def flush() -> None:
        if literal:
            nodes.append("".join(literal))
            literal.clear()

    while pos < len(text):
        if nested and text[pos] == "}":
            flush()
            return tuple(nodes), pos + 1
        if text.startswith("$$", pos):
            literal.append("$")
            pos += 2
        elif text.startswith("${", pos):
            match = _NAME_RE.match(text, pos + 2)
            if match is None:
                raise EnvResolveError(f"{owner}: invalid variable name at offset {pos + 2}")
            pos = match.end()
            if text.startswith("}", pos):
                ref = _Ref(match.group(), None)
                pos += 1
            elif text.startswith(":-", pos):
                default, pos = _parse_nodes(owner, text, pos + 2, nested=True)
                ref = _Ref(match.group(), default)
            else:
                raise EnvResolveError(f"{owner}: expected '}}' or ':-' at offset {pos}")
            flush()
            nodes.append(ref)
        else:
            literal.append(text[pos])
            pos += 1
    if nested:
        raise EnvResolveError(f"{owner}: unterminated '${{' in template")
    flush()
    return tuple(nodes), pos


class _Resolver:
    """Depth-first expansion with memoisation and cycle detection."""

    def __init__(self, templates: dict[str, tuple[_Node, ...]]) -> None:
        self._templates = templates
        self._done: dict[str, str | None] = {}
        self._stack: list[str] = []
        self._missing: set[MissingReference] = set()
        self._cycles: set[tuple[str, ...]] = set()

    def run(self) -> EnvResolution:
        for name in sorted(self._templates):
            self._resolve(name)
        values = {name: value for name, value in sorted(self._done.items()) if value is not None}
        return EnvResolution(
            values=values,
            unresolved=tuple(sorted(name for name, value in self._done.items() if value is None)),
            missing=tuple(sorted(self._missing, key=lambda ref: (ref.name, ref.referenced_by))),
            cycles=tuple(sorted(self._cycles)),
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
        value = self._render(name, self._templates[name])
        self._stack.pop()
        self._done[name] = value
        return value

    def _render(self, owner: str, nodes: tuple[_Node, ...]) -> str | None:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, str):
                parts.append(node)
                continue
            if node.name not in self._templates:
                if node.default is None:
                    self._missing.add(MissingReference(node.name, owner))
                    return None
                value = self._render(owner, node.default)
            else:
                value = self._resolve(node.name)
                if value == "" and node.default is not None:
                    value = self._render(owner, node.default)
            if value is None:
                return None
            parts.append(value)
        return "".join(parts)
