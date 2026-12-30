"""Resolve layered environment variable templates (variant d30a-176).

``resolve_env`` merges a sequence of layers (mappings of variable name to raw
value) where later layers override earlier ones, then expands references in
every value:

- ``${NAME}`` is replaced by the resolved value of ``NAME``;
- ``${NAME:-default}`` uses ``default`` when ``NAME`` is undefined or resolves
  to the empty string (shell semantics).  ``default`` may itself contain
  references and is only expanded when it is actually used;
- ``$$`` is a literal ``$``.

Any other use of ``$`` (a bare ``$``, ``$NAME``, ``${}``, ``${1X}``,
``${X:default}``, an unterminated ``${``) raises :class:`TemplateSyntaxError`.
A reference cycle raises :class:`EnvCycleError`.  References to undefined
variables without a default are not raised: they are reported as
:class:`MissingReference` diagnostics and every key depending on them, directly
or transitively, is listed as unresolved instead of receiving a value.

Variable names must match ``[A-Za-z_][A-Za-z0-9_]*`` and values must be
strings.  All output is sorted by key so results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
_NAME_RE = re.compile(_NAME_PATTERN)


class EnvResolveError(ValueError):
    """Base class for invalid environment templates."""


class TemplateSyntaxError(EnvResolveError):
    """A value of ``key`` is malformed at character offset ``position``."""

    def __init__(self, key: str, position: int, reason: str) -> None:
        super().__init__(f"{key}: {reason} at position {position}")
        self.key = key
        self.position = position
        self.reason = reason


class EnvCycleError(EnvResolveError):
    """Variables reference each other in a loop; ``cycle`` starts and ends on the same key."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("reference cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True)
class MissingReference:
    """``key`` references the undefined variable ``name`` without a default."""

    key: str
    name: str


@dataclass(frozen=True)
class EnvResolution:
    """Sorted result of :func:`resolve_env`.

    ``values`` maps every fully resolved key to its expanded value and
    ``origins`` maps every defined key to the index of the layer that supplied
    it.  ``missing`` lists direct references to undefined variables and
    ``unresolved`` lists keys that could not be expanded because of them.
    """

    values: dict[str, str]
    origins: dict[str, int]
    missing: tuple[MissingReference, ...]
    unresolved: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when every key was resolved."""
        return not self.unresolved


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Node, ...] | None


_Node = str | _Ref


def resolve_env(layers: Sequence[Mapping[str, str]]) -> EnvResolution:
    """Merge ``layers`` (lowest precedence first) and expand every template."""
    merged, origins = _merge_layers(layers)
    parsed = {key: _parse(key, value) for key, value in merged.items()}
    resolver = _Resolver(parsed)
    for key in parsed:
        resolver.resolve(key)
    values = {key: value for key, value in resolver.done.items() if value is not None}
    unresolved = tuple(key for key, value in resolver.done.items() if value is None)
    return EnvResolution(
        values=dict(sorted(values.items())),
        origins=origins,
        missing=tuple(sorted(set(resolver.missing), key=lambda ref: (ref.key, ref.name))),
        unresolved=tuple(sorted(unresolved)),
    )


def _merge_layers(layers: Sequence[Mapping[str, str]]) -> tuple[dict[str, str], dict[str, int]]:
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    origins: dict[str, int] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layer {index}: key {key!r} must be a string")
            if not re.fullmatch(_NAME_PATTERN, key):
                raise ValueError(f"layer {index}: invalid variable name {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"layer {index}: value of {key} must be a string")
            merged[key] = value
            origins[key] = index
    return dict(sorted(merged.items())), dict(sorted(origins.items()))


def _parse(key: str, text: str) -> tuple[_Node, ...]:
    nodes, _ = _parse_sequence(key, text, 0, nested=False)
    return nodes


def _parse_sequence(key: str, text: str, pos: int, *, nested: bool) -> tuple[tuple[_Node, ...], int]:
    """Parse literals and references up to the end, or up to ``}`` when ``nested``."""
    nodes: list[_Node] = []
    literal: list[str] = []

    def flush() -> None:
        if literal:
            nodes.append("".join(literal))
            literal.clear()

    while pos < len(text):
        char = text[pos]
        if char == "$":
            following = text[pos + 1 : pos + 2]
            if following == "$":
                literal.append("$")
                pos += 2
                continue
            if following != "{":
                raise TemplateSyntaxError(key, pos, "'$' must be followed by '{' or '$'")
            flush()
            ref, pos = _parse_reference(key, text, pos + 2)
            nodes.append(ref)
            continue
        if char == "}" and nested:
            flush()
            return tuple(nodes), pos
        literal.append(char)
        pos += 1
    if nested:
        raise TemplateSyntaxError(key, pos, "unterminated '${'")
    flush()
    return tuple(nodes), pos


def _parse_reference(key: str, text: str, pos: int) -> tuple[_Ref, int]:
    """Parse ``NAME}`` or ``NAME:-default}`` starting just after ``${``."""
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise TemplateSyntaxError(key, pos, "expected a variable name after '${'")
    name = match.group()
    pos = match.end()
    if text.startswith("}", pos):
        return _Ref(name, None), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse_sequence(key, text, pos + 2, nested=True)
        return _Ref(name, default), pos + 1
    if pos == len(text):
        raise TemplateSyntaxError(key, pos, "unterminated '${'")
    raise TemplateSyntaxError(key, pos, f"unexpected {text[pos]!r} in reference")


class _Resolver:
    def __init__(self, parsed: dict[str, tuple[_Node, ...]]) -> None:
        self.parsed = parsed
        self.done: dict[str, str | None] = {}
        self.missing: list[MissingReference] = []
        self._stack: list[str] = []

    def resolve(self, key: str) -> str | None:
        """Return the expanded value of ``key``, or ``None`` if it depends on a missing variable."""
        if key in self.done:
            return self.done[key]
        if key in self._stack:
            start = self._stack.index(key)
            raise EnvCycleError((*self._stack[start:], key))
        self._stack.append(key)
        value = self._render(key, self.parsed[key])
        self._stack.pop()
        self.done[key] = value
        return value

    def _render(self, owner: str, nodes: tuple[_Node, ...]) -> str | None:
        parts: list[str] = []
        failed = False
        for node in nodes:
            if isinstance(node, str):
                parts.append(node)
                continue
            value = self.resolve(node.name) if node.name in self.parsed else None
            if node.default is not None and (node.name not in self.parsed or value == ""):
                value = self._render(owner, node.default)
            elif node.name not in self.parsed:
                self.missing.append(MissingReference(owner, node.name))
            if value is None:
                failed = True
            else:
                parts.append(value)
        return None if failed else "".join(parts)
