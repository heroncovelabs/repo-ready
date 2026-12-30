"""Resolve layered environment variable templates (variant d30a-236).

Layers are mappings of variable names to template strings.  They are merged in
order, so a later layer overrides an earlier one, and every merged value is then
expanded.  The template syntax is a strict subset of POSIX shell expansion:

* ``${NAME}`` expands to the resolved value of ``NAME``.
* ``${NAME:-default}`` expands to ``NAME`` unless it is undefined or empty, in
  which case ``default`` (itself a template, evaluated lazily) is used.
* ``$$`` is a literal ``$``.  Any other ``$`` is a syntax error, as is an
  unterminated ``${`` or an invalid name.  A literal ``}`` is allowed outside a
  default but closes the default inside one.

A reference to an undefined variable without a default is reported as a
:class:`MissingReference` (and expands to the empty string) unless ``strict``
is set, in which case :class:`MissingKeyError` is raised.  Reference cycles
raise :class:`EnvCycleError`.  Output is deterministic: values and diagnostics
are sorted by name.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "MAX_DEPTH",
    "EnvCycleError",
    "EnvResolveError",
    "MissingKeyError",
    "MissingReference",
    "ResolvedEnv",
    "resolve_env",
]

MAX_DEPTH = 64
"""Maximum length of a reference chain and maximum nesting of defaults."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for invalid layers, malformed templates, or unresolvable values."""


@dataclass(frozen=True, order=True)
class MissingReference:
    """An undefined variable ``key`` referenced without a default by ``referenced_by``."""

    key: str
    referenced_by: str


class EnvCycleError(EnvResolveError):
    """Raised when variables reference each other in a loop."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("reference cycle: " + " -> ".join(cycle))


class MissingKeyError(EnvResolveError):
    """Raised in strict mode when templates reference undefined variables."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        self.missing = missing
        details = ", ".join(f"{ref.key} (referenced by {ref.referenced_by})" for ref in missing)
        super().__init__("undefined variables: " + details)


@dataclass(frozen=True)
class ResolvedEnv:
    """Fully expanded variables plus diagnostics.

    ``origins`` maps each name to the index of the layer that supplied it.
    """

    values: dict[str, str]
    origins: dict[str, int]
    missing: tuple[MissingReference, ...]


@dataclass(frozen=True)
class _Reference:
    name: str
    default: tuple[_Node, ...] | None


_Node = Union[str, _Reference]


def resolve_env(layers: Sequence[Mapping[str, str]], *, strict: bool = False) -> ResolvedEnv:
    """Merge ``layers`` (later wins) and expand every template.

    Raises :class:`EnvResolveError` for invalid input or malformed templates,
    :class:`EnvCycleError` for reference cycles and, when ``strict`` is true,
    :class:`MissingKeyError` for references to undefined variables.
    """
    if not isinstance(strict, bool):
        raise EnvResolveError("strict must be a bool")
    merged, origins = _merge(layers)

    templates: dict[str, tuple[_Node, ...]] = {}
    for name, template in merged.items():
        try:
            templates[name] = _parse(template)
        except EnvResolveError as exc:
            raise EnvResolveError(f"{name}: {exc}") from None

    resolver = _Resolver(templates)
    values = {name: resolver.resolve(name) for name in sorted(templates)}
    missing = tuple(sorted(resolver.missing))
    if strict and missing:
        raise MissingKeyError(missing)
    return ResolvedEnv(
        values=values,
        origins={name: origins[name] for name in sorted(origins)},
        missing=missing,
    )


def _merge(layers: Sequence[Mapping[str, str]]) -> tuple[dict[str, str], dict[str, int]]:
    if not isinstance(layers, (list, tuple)):
        raise EnvResolveError("layers must be a list or tuple of mappings")
    merged: dict[str, str] = {}
    origins: dict[str, int] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping")
        for name, value in layer.items():
            if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
                raise EnvResolveError(f"layer {index}: invalid variable name {name!r}")
            if not isinstance(value, str):
                raise EnvResolveError(f"layer {index}: value of {name} must be a string")
            if "\x00" in value:
                raise EnvResolveError(f"layer {index}: value of {name} contains a NUL character")
            merged[name] = value
            origins[name] = index
    return merged, origins


def _parse(text: str) -> tuple[_Node, ...]:
    nodes, _ = _parse_sequence(text, 0, depth=0)
    return nodes


def _parse_sequence(text: str, pos: int, depth: int) -> tuple[tuple[_Node, ...], int]:
    """Parse from ``pos`` to the end, or up to the ``}`` closing a default when ``depth > 0``."""
    nodes: list[_Node] = []
    literal: list[str] = []
    while pos < len(text):
        char = text[pos]
        if char == "}" and depth > 0:
            break
        if char != "$":
            literal.append(char)
            pos += 1
            continue
        following = text[pos + 1 : pos + 2]
        if following == "$":
            literal.append("$")
            pos += 2
            continue
        if following != "{":
            raise EnvResolveError(f"bare '$' at offset {pos}; write '$$' for a literal dollar")
        if literal:
            nodes.append("".join(literal))
            literal = []
        reference, pos = _parse_reference(text, pos + 2, depth)
        nodes.append(reference)
    else:
        if depth > 0:
            raise EnvResolveError("unterminated '${'")
    if literal:
        nodes.append("".join(literal))
    return tuple(nodes), pos


def _parse_reference(text: str, pos: int, depth: int) -> tuple[_Reference, int]:
    """Parse ``NAME}`` or ``NAME:-default}`` starting just after ``${``."""
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise EnvResolveError(f"expected a variable name at offset {pos}")
    name = match.group()
    pos = match.end()
    if text.startswith("}", pos):
        return _Reference(name, None), pos + 1
    if text.startswith(":-", pos):
        if depth >= MAX_DEPTH:
            raise EnvResolveError(f"defaults nested deeper than {MAX_DEPTH} levels")
        default, pos = _parse_sequence(text, pos + 2, depth + 1)
        return _Reference(name, default), pos + 1
    if pos >= len(text):
        raise EnvResolveError("unterminated '${'")
    raise EnvResolveError(f"expected '}}' or ':-' at offset {pos}")


class _Resolver:
    def __init__(self, templates: dict[str, tuple[_Node, ...]]) -> None:
        self._templates = templates
        self._resolved: dict[str, str] = {}
        self._stack: list[str] = []
        self.missing: set[MissingReference] = set()

    def resolve(self, name: str) -> str:
        if name in self._resolved:
            return self._resolved[name]
        if name in self._stack:
            start = self._stack.index(name)
            raise EnvCycleError(tuple(self._stack[start:]) + (name,))
        if len(self._stack) >= MAX_DEPTH:
            raise EnvResolveError(f"reference chain longer than {MAX_DEPTH} at {name}")
        self._stack.append(name)
        value = self._render(self._templates[name], name)
        self._stack.pop()
        self._resolved[name] = value
        return value

    def _render(self, nodes: tuple[_Node, ...], owner: str) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, str):
                parts.append(node)
                continue
            value = self.resolve(node.name) if node.name in self._templates else ""
            if value == "" and node.default is not None:
                value = self._render(node.default, owner)
            elif node.name not in self._templates and node.default is None:
                self.missing.add(MissingReference(node.name, owner))
            parts.append(value)
        return "".join(parts)
