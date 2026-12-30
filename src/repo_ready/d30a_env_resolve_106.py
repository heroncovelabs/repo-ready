"""Resolve layered environment variable templates (variant d30a-106).

Each :class:`EnvLayer` maps variable names to template strings.  Layers are
applied in order, so a later layer overrides a key defined by an earlier one.
:func:`resolve_env` then expands every template against the merged keys and
returns an :class:`EnvResolution` with keys in sorted order.

Template syntax:

* ``${NAME}`` expands to the resolved value of ``NAME``.
* ``${NAME:-default}`` expands to ``default`` when ``NAME`` is undefined or
  resolves to the empty string.  The default is itself a template and may
  contain further references; it cannot contain a literal ``}``.
* ``$$`` is a literal ``$``.  Any other ``$`` is a syntax error.

Names must match ``[A-Za-z_][A-Za-z0-9_]*``.  Every template is parsed up
front, so a malformed template fails even if its value is never needed.
References that form a cycle raise :class:`EnvCycleError`.  A reference to an
undefined name without a default is reported as a :class:`MissingReference`;
the referencing key and every key depending on it are left unresolved.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Union

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for invalid layers or templates that cannot be resolved."""


class TemplateSyntaxError(EnvResolveError):
    """Raised when a template is malformed."""

    def __init__(self, layer: str, key: str, position: int, reason: str) -> None:
        self.layer = layer
        self.key = key
        self.position = position
        self.reason = reason
        super().__init__(f"layer {layer!r} key {key!r}: {reason} at position {position}")


class EnvCycleError(EnvResolveError):
    """Raised when variables reference each other in a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("reference cycle: " + " -> ".join(cycle))


class MissingVariableError(EnvResolveError):
    """Raised by ``resolve_env(..., strict=True)`` when references are missing."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        self.missing = missing
        details = ", ".join(f"{m.name} (referenced by {m.referenced_by})" for m in missing)
        super().__init__(f"undefined variable(s): {details}")


@dataclass(frozen=True)
class EnvLayer:
    """A named set of variable templates; ``values`` is copied in sorted order."""

    name: str
    values: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise EnvResolveError("layer name must be a non-empty string")
        if not isinstance(self.values, Mapping):
            raise EnvResolveError(f"layer {self.name!r}: values must be a mapping")
        for key, value in self.values.items():
            if not isinstance(key, str) or not _NAME.fullmatch(key):
                raise EnvResolveError(f"layer {self.name!r}: invalid variable name {key!r}")
            if not isinstance(value, str):
                raise EnvResolveError(f"layer {self.name!r} key {key!r}: value must be a string")
            if "\x00" in value:
                raise EnvResolveError(f"layer {self.name!r} key {key!r}: value contains NUL")
        object.__setattr__(self, "values", dict(sorted(self.values.items())))


@dataclass(frozen=True)
class MissingReference:
    """``referenced_by`` uses ``name``, which is undefined and has no default."""

    name: str
    referenced_by: str


@dataclass(frozen=True)
class EnvResolution:
    """Outcome of :func:`resolve_env`; all collections are sorted by key.

    ``values`` holds every fully resolved key, ``sources`` names the layer
    whose definition won for each defined key, and ``unresolved`` lists keys
    that could not be expanded because of ``missing`` references.
    """

    values: dict[str, str]
    sources: dict[str, str]
    missing: tuple[MissingReference, ...] = ()
    unresolved: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.missing


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Node, ...] | None


_Node = Union[str, _Ref]


class _ParseError(Exception):
    def __init__(self, position: int, reason: str) -> None:
        super().__init__(reason)
        self.position = position
        self.reason = reason


def _parse(text: str, start: int = 0, nested: bool = False) -> tuple[tuple[_Node, ...], int]:
    """Parse ``text`` from ``start``; a nested parse stops at its closing ``}``."""
    nodes: list[_Node] = []
    literal: list[str] = []

    def flush() -> None:
        if literal:
            nodes.append("".join(literal))
            literal.clear()

    i = start
    while i < len(text):
        char = text[i]
        if char == "}" and nested:
            flush()
            return tuple(nodes), i
        if char != "$":
            literal.append(char)
            i += 1
            continue
        following = text[i + 1 : i + 2]
        if following == "$":
            literal.append("$")
            i += 2
            continue
        if following != "{":
            raise _ParseError(i, "'$' must be followed by '{' or '$'")
        match = _NAME.match(text, i + 2)
        if match is None:
            raise _ParseError(i + 2, "expected a variable name")
        end = match.end()
        default: tuple[_Node, ...] | None = None
        if text.startswith(":-", end):
            default, end = _parse(text, end + 2, nested=True)
        elif end < len(text) and text[end] != "}":
            raise _ParseError(end, "expected '}' or ':-'")
        if end >= len(text):
            raise _ParseError(i, "unterminated '${'")
        flush()
        nodes.append(_Ref(match.group(), default))
        i = end + 1
    if nested:
        raise _ParseError(start, "unterminated default")
    flush()
    return tuple(nodes), i


class _Resolver:
    def __init__(self, templates: dict[str, tuple[_Node, ...]]) -> None:
        self.templates = templates
        self.cache: dict[str, str | None] = {}
        self.stack: list[str] = []
        self.missing: set[MissingReference] = set()

    def resolve(self, key: str) -> str | None:
        if key in self.cache:
            return self.cache[key]
        if key in self.stack:
            raise EnvCycleError(tuple(self.stack[self.stack.index(key) :]) + (key,))
        self.stack.append(key)
        value = self.render(self.templates[key], key)
        self.stack.pop()
        self.cache[key] = value
        return value

    def render(self, nodes: tuple[_Node, ...], owner: str) -> str | None:
        parts: list[str] = []
        complete = True
        for node in nodes:
            if isinstance(node, str):
                parts.append(node)
                continue
            if node.name in self.templates:
                value = self.resolve(node.name)
                if value == "" and node.default is not None:
                    value = self.render(node.default, owner)
            elif node.default is not None:
                value = self.render(node.default, owner)
            else:
                self.missing.add(MissingReference(node.name, owner))
                value = None
            if value is None:
                complete = False
            else:
                parts.append(value)
        return "".join(parts) if complete else None


def resolve_env(layers: Sequence[EnvLayer], *, strict: bool = False) -> EnvResolution:
    """Merge ``layers`` in order and expand every template.

    With ``strict=True`` any missing reference raises
    :class:`MissingVariableError` instead of being reported.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of EnvLayer")
    seen: set[str] = set()
    templates: dict[str, tuple[_Node, ...]] = {}
    sources: dict[str, str] = {}
    for layer in layers:
        if not isinstance(layer, EnvLayer):
            raise EnvResolveError("layers must be a sequence of EnvLayer")
        if layer.name in seen:
            raise EnvResolveError(f"duplicate layer name {layer.name!r}")
        seen.add(layer.name)
        for key, text in layer.values.items():
            try:
                templates[key] = _parse(text)[0]
            except _ParseError as exc:
                raise TemplateSyntaxError(layer.name, key, exc.position, exc.reason) from None
            sources[key] = layer.name

    resolver = _Resolver(templates)
    values: dict[str, str] = {}
    unresolved: list[str] = []
    for key in sorted(templates):
        value = resolver.resolve(key)
        if value is None:
            unresolved.append(key)
        else:
            values[key] = value
    missing = tuple(sorted(resolver.missing, key=lambda m: (m.referenced_by, m.name)))
    if strict and missing:
        raise MissingVariableError(missing)
    return EnvResolution(
        values=values,
        sources=dict(sorted(sources.items())),
        missing=missing,
        unresolved=tuple(unresolved),
    )
