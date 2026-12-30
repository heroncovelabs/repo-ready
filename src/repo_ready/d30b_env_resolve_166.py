"""Resolve layered environment variable templates (variant d30b-166).

Layers are merged in order, later layers overriding earlier ones. Values may
reference other variables as ``${NAME}`` or ``${NAME:-default}``; the default
is used when ``NAME`` is unset or resolves to an empty string, and may itself
contain references. ``$$`` produces a literal ``$``; any other ``$`` is a
syntax error. Every layer value is parsed, so a malformed value is rejected
even when a later layer overrides it.

Self references and longer reference loops raise :class:`CycleError`.
References to unset variables without a default expand to ``""`` and are
reported as :class:`MissingReference` diagnostics, or raise
:class:`MissingVariableError` when ``strict=True``. Results are ordered by
variable name, so output is deterministic regardless of layer order.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

__all__ = [
    "MAX_CHAIN_DEPTH",
    "MAX_NESTING_DEPTH",
    "CycleError",
    "EnvResolveError",
    "MissingReference",
    "MissingVariableError",
    "Resolution",
    "resolve_env",
]

MAX_CHAIN_DEPTH = 64  # variables being resolved at once (V0 -> V1 -> ... -> V63)
MAX_NESTING_DEPTH = 8  # ``${`` levels inside one value, counting nested defaults

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for invalid names, malformed templates, or unresolvable references."""


class CycleError(EnvResolveError):
    """Raised when variables reference each other in a loop."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("reference cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True, order=True)
class MissingReference:
    """``key``'s template references ``name``, which is not defined in any layer."""

    key: str
    name: str


class MissingVariableError(EnvResolveError):
    """Raised in strict mode when any reference has no value and no default."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        detail = ", ".join(f"{ref.key} -> {ref.name}" for ref in missing)
        super().__init__(f"undefined variables referenced: {detail}")
        self.missing = missing


@dataclass(frozen=True)
class Resolution:
    """Fully expanded values (sorted by name) and diagnostics for missing references."""

    values: Mapping[str, str]
    missing: tuple[MissingReference, ...]

    @property
    def complete(self) -> bool:
        return not self.missing


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[str | _Ref, ...] | None


_Template = tuple[str | _Ref, ...]


def resolve_env(layers: Sequence[Mapping[str, str]], *, strict: bool = False) -> Resolution:
    """Merge ``layers`` (later wins) and expand every variable's template."""
    if not isinstance(strict, bool):
        raise TypeError("strict must be a bool")
    templates = _merge(layers)
    resolver = _Resolver(templates)
    values = {key: resolver.resolve(key) for key in sorted(templates)}
    missing = tuple(sorted(resolver.missing))
    if strict and missing:
        raise MissingVariableError(missing)
    return Resolution(MappingProxyType(values), missing)


def _merge(layers: Sequence[Mapping[str, str]]) -> dict[str, _Template]:
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    merged: dict[str, _Template] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layer {index}: variable names must be strings, got {type(key).__name__}")
            if _NAME_RE.fullmatch(key) is None:
                raise EnvResolveError(f"layer {index}: invalid variable name {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"layer {index}: value of {key} must be a string, got {type(value).__name__}")
            if "\x00" in value:
                raise EnvResolveError(f"layer {index}: value of {key} contains a NUL character")
            merged[key] = _parse(value, f"layer {index}: {key}")
    return merged


def _parse(text: str, label: str) -> _Template:
    parts, _ = _parse_parts(text, 0, label, depth=0)
    return parts


def _parse_parts(text: str, pos: int, label: str, depth: int) -> tuple[_Template, int]:
    """Parse literals and references up to the end of ``text`` or, inside a default, a ``}``."""
    parts: list[str | _Ref] = []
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
            raise EnvResolveError(f"{label}: stray '$' at offset {pos}; use '$$' for a literal '$'")
        if literal:
            parts.append("".join(literal))
            literal = []
        ref, pos = _parse_ref(text, pos + 2, label, depth)
        parts.append(ref)
    if literal:
        parts.append("".join(literal))
    return tuple(parts), pos


def _parse_ref(text: str, pos: int, label: str, depth: int) -> tuple[_Ref, int]:
    """Parse ``NAME}`` or ``NAME:-default}`` starting just after ``${``."""
    if depth >= MAX_NESTING_DEPTH:
        raise EnvResolveError(f"{label}: references nested deeper than {MAX_NESTING_DEPTH} levels")
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise EnvResolveError(f"{label}: invalid variable name at offset {pos}")
    name, pos = match.group(), match.end()
    if text.startswith("}", pos):
        return _Ref(name, None), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse_parts(text, pos + 2, label, depth + 1)
        if text.startswith("}", pos):
            return _Ref(name, default), pos + 1
    elif pos < len(text):
        raise EnvResolveError(f"{label}: unexpected {text[pos]!r} at offset {pos} in reference to {name}")
    raise EnvResolveError(f"{label}: unterminated reference to {name}")


class _Resolver:
    def __init__(self, templates: dict[str, _Template]) -> None:
        self._templates = templates
        self._values: dict[str, str] = {}
        self._stack: list[str] = []
        self.missing: set[MissingReference] = set()

    def resolve(self, key: str) -> str:
        if key in self._values:
            return self._values[key]
        if key in self._stack:
            start = self._stack.index(key)
            raise CycleError((*self._stack[start:], key))
        if len(self._stack) >= MAX_CHAIN_DEPTH:
            raise EnvResolveError(f"reference chain from {self._stack[0]} exceeds {MAX_CHAIN_DEPTH} variables")
        self._stack.append(key)
        value = self._render(self._templates[key], key)
        self._stack.pop()
        self._values[key] = value
        return value

    def _render(self, parts: _Template, key: str) -> str:
        out: list[str] = []
        for part in parts:
            if isinstance(part, str):
                out.append(part)
                continue
            defined = part.name in self._templates
            value = self.resolve(part.name) if defined else ""
            if value:
                out.append(value)
            elif part.default is not None:
                out.append(self._render(part.default, key))
            elif not defined:
                self.missing.add(MissingReference(key, part.name))
        return "".join(out)
