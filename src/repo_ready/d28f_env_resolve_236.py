"""Resolve layered environment variable templates (variant d28f-236).

``resolve_env(layers)`` merges a sequence of ``name -> template`` mappings,
later layers overriding earlier ones, and expands every template against the
merged result.  The template syntax is a small, shell-like subset:

- ``${NAME}`` expands to the resolved value of ``NAME``;
- ``${NAME:-default}`` expands to ``default`` when ``NAME`` is undefined or
  resolves to the empty string.  The default is itself a template, so
  ``${A:-${B}}`` nests, and it is only expanded when it is actually used;
- ``$$`` is an escaped literal ``$``; any other ``$`` is kept as is.

A default cannot contain a literal ``}`` because that character ends it.

References to undefined variables without a default expand to the empty
string and are reported as :class:`MissingReference` diagnostics, or raised as
:class:`MissingVariableError` when ``strict=True``.  Reference cycles raise
:class:`EnvCycleError` naming the cycle, and malformed templates raise
:class:`EnvTemplateError` naming the variable and offset.

Output is deterministic: resolved values and diagnostics are sorted by
variable name, and variables are visited in sorted order so the same cycle is
always reported first.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "EnvCycleError",
    "EnvResolution",
    "EnvResolveError",
    "EnvTemplateError",
    "MissingReference",
    "MissingVariableError",
    "merge_layers",
    "resolve_env",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for invalid names, malformed templates, cycles and misses."""


class EnvTemplateError(EnvResolveError):
    """A template is malformed; ``variable`` and ``position`` locate it."""

    def __init__(self, variable: str, position: int, reason: str) -> None:
        super().__init__(f"{variable}: {reason} at offset {position}")
        self.variable = variable
        self.position = position
        self.reason = reason


class EnvCycleError(EnvResolveError):
    """Templates reference each other in a loop; ``cycle`` starts and ends on the same name."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("reference cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True, order=True)
class MissingReference:
    """``variable``'s template references the undefined ``reference`` without a default."""

    variable: str
    reference: str


class MissingVariableError(EnvResolveError):
    """Raised in strict mode when any reference cannot be satisfied."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        details = ", ".join(f"{item.variable} -> {item.reference}" for item in missing)
        super().__init__(f"undefined references: {details}")
        self.missing = missing


@dataclass(frozen=True)
class EnvResolution:
    """Resolved values sorted by name plus sorted missing-reference diagnostics."""

    values: dict[str, str]
    missing: tuple[MissingReference, ...]

    @property
    def ok(self) -> bool:
        """True when every reference was satisfied."""
        return not self.missing


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Node, ...] | None


_Node = Union[str, _Ref]


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Validate ``layers`` and merge them, later layers winning; keys are sorted."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, got {type(layers).__name__}")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for name, value in layer.items():
            if not isinstance(name, str):
                raise TypeError(f"layer {index}: variable names must be str, got {type(name).__name__}")
            if not _NAME_RE.fullmatch(name):
                raise EnvResolveError(f"layer {index}: invalid variable name {name!r}")
            if not isinstance(value, str):
                raise TypeError(f"layer {index}: value of {name} must be str, got {type(value).__name__}")
            merged[name] = value
    return dict(sorted(merged.items()))


def resolve_env(layers: Sequence[Mapping[str, str]], *, strict: bool = False) -> EnvResolution:
    """Merge ``layers`` and expand every template against the merged variables."""
    merged = merge_layers(layers)
    templates = {name: _parse(name, value) for name, value in merged.items()}
    resolver = _Resolver(templates)
    values = {name: resolver.resolve(name) for name in templates}
    missing = tuple(sorted(resolver.missing))
    if strict and missing:
        raise MissingVariableError(missing)
    return EnvResolution(values=values, missing=missing)


def _parse(variable: str, text: str) -> tuple[_Node, ...]:
    nodes, _ = _parse_nodes(variable, text, 0, nested=False)
    return nodes


def _parse_nodes(variable: str, text: str, pos: int, *, nested: bool) -> tuple[tuple[_Node, ...], int]:
    """Parse from ``pos`` up to the end of text, or up to ``}`` when ``nested``."""
    nodes: list[_Node] = []
    literal: list[str] = []
    while pos < len(text):
        char = text[pos]
        if nested and char == "}":
            break
        if text.startswith("$$", pos):
            literal.append("$")
            pos += 2
        elif text.startswith("${", pos):
            if literal:
                nodes.append("".join(literal))
                literal.clear()
            ref, pos = _parse_ref(variable, text, pos)
            nodes.append(ref)
        else:
            literal.append(char)
            pos += 1
    if literal:
        nodes.append("".join(literal))
    return tuple(nodes), pos


def _parse_ref(variable: str, text: str, start: int) -> tuple[_Ref, int]:
    """Parse ``${NAME}`` or ``${NAME:-default}`` starting at the ``$``."""
    match = _NAME_RE.match(text, start + 2)
    if match is None:
        raise EnvTemplateError(variable, start, "expected a variable name after '${'")
    name, pos = match.group(), match.end()
    default: tuple[_Node, ...] | None = None
    if text.startswith(":-", pos):
        default, pos = _parse_nodes(variable, text, pos + 2, nested=True)
    if pos >= len(text):
        raise EnvTemplateError(variable, start, "unterminated '${'")
    if text[pos] != "}":
        raise EnvTemplateError(variable, pos, f"unexpected {text[pos]!r} in reference")
    return _Ref(name, default), pos + 1


class _Resolver:
    def __init__(self, templates: Mapping[str, tuple[_Node, ...]]) -> None:
        self._templates = templates
        self._resolved: dict[str, str] = {}
        self._stack: list[str] = []
        self.missing: set[MissingReference] = set()

    def resolve(self, name: str) -> str:
        if name in self._resolved:
            return self._resolved[name]
        if name in self._stack:
            cycle = self._stack[self._stack.index(name) :] + [name]
            raise EnvCycleError(tuple(cycle))
        self._stack.append(name)
        value = self._render(name, self._templates[name])
        self._stack.pop()
        self._resolved[name] = value
        return value

    def _render(self, owner: str, nodes: tuple[_Node, ...]) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, str):
                parts.append(node)
                continue
            value = self.resolve(node.name) if node.name in self._templates else None
            if node.default is not None and not value:
                parts.append(self._render(owner, node.default))
            elif value is None:
                self.missing.add(MissingReference(owner, node.name))
            else:
                parts.append(value)
        return "".join(parts)
