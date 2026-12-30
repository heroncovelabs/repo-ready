"""Resolve layered environment variable templates (variant d30a-216).

Each :class:`EnvLayer` maps variable names to template strings.  Layers are
merged in order, so a later layer overrides an earlier one, and then every
template is expanded against the merged set by :func:`resolve_env`.

Template syntax:

* ``${NAME}`` expands to the resolved value of ``NAME``.
* ``${NAME:-default}`` expands to ``default`` when ``NAME`` is unset or
  resolves to the empty string.  The default may itself contain references,
  which are only evaluated when the default is used.
* ``$$`` is a literal ``$``.  Any other ``$`` is malformed.

Variable names must match ``[A-Za-z_][A-Za-z0-9_]*``.  Reference cycles raise
:class:`EnvCycleError`; references to unset variables without a default are
reported as :class:`MissingReference` diagnostics and, in strict mode, raise
:class:`UnresolvedVariableError`.  All results are sorted by variable name.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Union

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Control characters and Unicode line/paragraph separators are never allowed.
_LAYER_FORBIDDEN = r"\x00-\x1f\x7f-\x9f\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}"
_LAYER_NAME = re.compile(rf"[^\s{_LAYER_FORBIDDEN}](?:[^{_LAYER_FORBIDDEN}]*[^\s{_LAYER_FORBIDDEN}])?")


class EnvResolveError(ValueError):
    """Raised for malformed layers, templates or arguments."""


class EnvCycleError(EnvResolveError):
    """Raised when variables reference each other in a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("reference cycle: " + " -> ".join(cycle))


class UnresolvedVariableError(EnvResolveError):
    """Raised in strict mode when references have no value and no default."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        self.missing = missing
        details = ", ".join(f"{ref.name} (referenced by {ref.referenced_by})" for ref in missing)
        super().__init__(f"unresolved variable(s): {details}")


@dataclass(frozen=True, order=True)
class MissingReference:
    """A reference to ``name`` from the template of ``referenced_by``."""

    name: str
    referenced_by: str


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Node, ...] | None


_Node = Union[str, _Ref]


@dataclass(frozen=True)
class EnvLayer:
    """A named set of variable templates; validated at construction."""

    name: str
    values: Mapping[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _LAYER_NAME.fullmatch(self.name):
            raise EnvResolveError(f"layer name must be a non-empty single-line string without surrounding whitespace: {self.name!r}")
        if not isinstance(self.values, Mapping):
            raise EnvResolveError(f"layer {self.name!r}: values must be a mapping, got {type(self.values).__name__}")
        for key, template in self.values.items():
            if not isinstance(key, str) or not _NAME.fullmatch(key):
                raise EnvResolveError(f"layer {self.name!r}: invalid variable name {key!r}")
            if not isinstance(template, str):
                raise EnvResolveError(f"layer {self.name!r}: value of {key} must be a string, got {type(template).__name__}")
            try:
                parse_template(template)
            except EnvResolveError as exc:
                raise EnvResolveError(f"layer {self.name!r}: variable {key}: {exc}") from None
        object.__setattr__(self, "values", MappingProxyType(dict(sorted(self.values.items()))))


@dataclass(frozen=True)
class ResolvedEnv:
    """Resolved values, the layer each variable came from, and diagnostics."""

    values: Mapping[str, str]
    sources: Mapping[str, str]
    missing: tuple[MissingReference, ...]


def parse_template(template: str) -> tuple[_Node, ...]:
    """Parse ``template`` into literal strings and references.

    Raises :class:`EnvResolveError` if the template is malformed.
    """
    if not isinstance(template, str):
        raise EnvResolveError(f"template must be a string, got {type(template).__name__}")
    try:
        nodes, _ = _parse(template, 0, in_default=False)
    except RecursionError:
        raise EnvResolveError("defaults are nested too deeply") from None
    return nodes


def _parse(text: str, pos: int, *, in_default: bool) -> tuple[tuple[_Node, ...], int]:
    nodes: list[_Node] = []
    literal: list[str] = []

    def flush() -> None:
        if literal:
            nodes.append("".join(literal))
            literal.clear()

    while pos < len(text):
        char = text[pos]
        if in_default and char == "}":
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
            raise EnvResolveError(f"bare '$' at offset {pos}; use '$$' for a literal dollar")
        flush()
        start = pos
        match = _NAME.match(text, pos + 2)
        if match is None:
            raise EnvResolveError(f"expected a variable name after '${{' at offset {start}")
        name, pos = match.group(), match.end()
        if text.startswith("}", pos):
            nodes.append(_Ref(name, None))
            pos += 1
        elif text.startswith(":-", pos):
            default, pos = _parse(text, pos + 2, in_default=True)
            if pos >= len(text):
                raise EnvResolveError(f"unterminated '${{' at offset {start}")
            nodes.append(_Ref(name, default))
            pos += 1
        elif pos >= len(text):
            raise EnvResolveError(f"unterminated '${{' at offset {start}")
        else:
            raise EnvResolveError(f"unexpected {text[pos]!r} at offset {pos}; expected '}}' or ':-'")
    flush()
    return tuple(nodes), pos


class _Resolver:
    def __init__(self, templates: Mapping[str, tuple[_Node, ...]]) -> None:
        self._templates = templates
        self._resolved: dict[str, str] = {}
        self._stack: list[str] = []
        self.missing: set[MissingReference] = set()

    def value(self, name: str) -> str:
        if name in self._resolved:
            return self._resolved[name]
        if name in self._stack:
            raise EnvCycleError(tuple(self._stack[self._stack.index(name) :]) + (name,))
        self._stack.append(name)
        result = self._render(self._templates[name], name)
        self._stack.pop()
        self._resolved[name] = result
        return result

    def _render(self, nodes: tuple[_Node, ...], owner: str) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, str):
                parts.append(node)
                continue
            value = self.value(node.name) if node.name in self._templates else None
            if not value and node.default is not None:
                value = self._render(node.default, owner)
            elif value is None:
                self.missing.add(MissingReference(node.name, owner))
                value = ""
            parts.append(value)
        return "".join(parts)


def resolve_env(layers: Sequence[EnvLayer], *, strict: bool = True) -> ResolvedEnv:
    """Merge ``layers`` (later wins) and expand every template.

    Unresolvable references expand to ``""`` and are listed in
    :attr:`ResolvedEnv.missing`; with ``strict=True`` they raise
    :class:`UnresolvedVariableError` instead.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of EnvLayer")
    if not isinstance(strict, bool):
        raise EnvResolveError("strict must be a bool")
    seen: set[str] = set()
    merged: dict[str, str] = {}
    sources: dict[str, str] = {}
    for layer in layers:
        if not isinstance(layer, EnvLayer):
            raise EnvResolveError(f"layers must contain EnvLayer instances, got {type(layer).__name__}")
        if layer.name in seen:
            raise EnvResolveError(f"duplicate layer name {layer.name!r}")
        seen.add(layer.name)
        for key, template in layer.values.items():
            merged[key] = template
            sources[key] = layer.name

    names = sorted(merged)
    resolver = _Resolver({name: parse_template(merged[name]) for name in names})
    try:
        values = {name: resolver.value(name) for name in names}
    except RecursionError:
        raise EnvResolveError("reference chain is nested too deeply") from None
    missing = tuple(sorted(resolver.missing))
    if strict and missing:
        raise UnresolvedVariableError(missing)
    return ResolvedEnv(
        values=MappingProxyType(values),
        sources=MappingProxyType({name: sources[name] for name in names}),
        missing=missing,
    )
