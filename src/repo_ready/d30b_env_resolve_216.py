"""Resolve layered environment variable templates (variant d30b-216).

Layers are applied in order: a key defined in a later layer overrides the same
key from an earlier one. Values may reference other keys as ``${NAME}`` or
``${NAME:-default}``; the default is used when ``NAME`` is unset or empty and
may itself contain references (but not a literal ``}``). ``$$`` produces a
literal ``$`` and any other ``$`` is rejected.

Self-references and longer reference cycles raise :class:`CycleError`.
References to undefined keys raise :class:`MissingKeyError`, or with
``strict=False`` expand to an empty string and are reported in
:attr:`Resolution.missing`. Output mappings are sorted by key.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

MAX_NESTING = 32

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LAYER_NAME_RE = re.compile(r"[A-Za-z0-9_.-]+")


class EnvResolveError(ValueError):
    """Raised for malformed layers, templates or arguments."""


class CycleError(EnvResolveError):
    """Raised when keys reference each other in a loop."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("reference cycle: " + " -> ".join(cycle))


@dataclass(frozen=True, order=True)
class MissingReference:
    """An undefined ``key`` referenced without a default by ``referenced_by``."""

    key: str
    referenced_by: str


class MissingKeyError(EnvResolveError):
    """Raised in strict mode when references point at undefined keys."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        self.missing = missing
        details = ", ".join(f"{ref.key} (referenced by {ref.referenced_by})" for ref in missing)
        super().__init__("undefined keys: " + details)


@dataclass(frozen=True)
class Layer:
    """A named set of raw ``KEY -> template`` values."""

    name: str
    values: Mapping[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _LAYER_NAME_RE.fullmatch(self.name):
            raise EnvResolveError(f"invalid layer name: {self.name!r}")
        if not isinstance(self.values, Mapping):
            raise EnvResolveError(f"layer {self.name}: values must be a mapping")
        for key, value in self.values.items():
            if not isinstance(key, str) or not _NAME_RE.fullmatch(key):
                raise EnvResolveError(f"layer {self.name}: invalid key {key!r}")
            if not isinstance(value, str):
                raise EnvResolveError(f"layer {self.name}: value of {key} must be a string")
            if "\x00" in value:
                raise EnvResolveError(f"layer {self.name}: value of {key} contains a NUL character")
            _parse(value, key)
        object.__setattr__(self, "values", MappingProxyType(dict(sorted(self.values.items()))))


@dataclass(frozen=True)
class Resolution:
    """Resolved values, the layer each key came from, and missing references."""

    values: Mapping[str, str]
    sources: Mapping[str, str]
    missing: tuple[MissingReference, ...] = ()


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Part, ...] | None


_Part = str | _Ref


def _parse(text: str, key: str) -> tuple[_Part, ...]:
    parts, _ = _parse_parts(text, 0, key, depth=0)
    return parts


def _parse_parts(text: str, pos: int, key: str, depth: int) -> tuple[tuple[_Part, ...], int]:
    """Parse from ``pos``; nested (default) parsing stops before a ``}``."""
    if depth > MAX_NESTING:
        raise EnvResolveError(f"{key}: defaults nested deeper than {MAX_NESTING} levels")
    parts: list[_Part] = []
    literal: list[str] = []
    while pos < len(text):
        char = text[pos]
        if depth and char == "}":
            break
        if char != "$":
            literal.append(char)
            pos += 1
            continue
        follower = text[pos + 1 : pos + 2]
        if follower == "$":
            literal.append("$")
            pos += 2
            continue
        if follower != "{":
            raise EnvResolveError(f"{key}: '$' at offset {pos} must start '${{NAME}}' or be escaped as '$$'")
        start = pos
        match = _NAME_RE.match(text, pos + 2)
        if match is None:
            raise EnvResolveError(f"{key}: invalid variable name at offset {pos + 2}")
        name, pos = match.group(), match.end()
        default = None
        if text.startswith(":-", pos):
            default, pos = _parse_parts(text, pos + 2, key, depth + 1)
        if not text.startswith("}", pos):
            raise EnvResolveError(f"{key}: reference to {name} at offset {start} is not closed by '}}'")
        pos += 1
        if literal:
            parts.append("".join(literal))
            literal = []
        parts.append(_Ref(name, default))
    if literal:
        parts.append("".join(literal))
    return tuple(parts), pos


def resolve(layers: Sequence[Layer], *, strict: bool = True) -> Resolution:
    """Merge ``layers`` in order and expand every value's references."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of Layer objects")
    if not isinstance(strict, bool):
        raise EnvResolveError("strict must be a bool")
    raw: dict[str, str] = {}
    sources: dict[str, str] = {}
    layer_names: set[str] = set()
    for layer in layers:
        if not isinstance(layer, Layer):
            raise EnvResolveError(f"expected a Layer, got {type(layer).__name__}")
        if layer.name in layer_names:
            raise EnvResolveError(f"duplicate layer name: {layer.name}")
        layer_names.add(layer.name)
        for key, value in layer.values.items():
            raw[key] = value
            sources[key] = layer.name

    templates = {key: _parse(value, key) for key, value in sorted(raw.items())}
    resolved: dict[str, str] = {}
    missing: set[MissingReference] = set()
    stack: list[str] = []

    def expand_key(key: str) -> str:
        if key in resolved:
            return resolved[key]
        if key in stack:
            raise CycleError((*stack[stack.index(key) :], key))
        stack.append(key)
        resolved[key] = expand_parts(templates[key], key)
        stack.pop()
        return resolved[key]

    def expand_parts(parts: tuple[_Part, ...], owner: str) -> str:
        pieces: list[str] = []
        for part in parts:
            if isinstance(part, str):
                pieces.append(part)
                continue
            value = expand_key(part.name) if part.name in templates else None
            if not value and part.default is not None:
                value = expand_parts(part.default, owner)
            elif value is None:
                missing.add(MissingReference(part.name, owner))
                value = ""
            pieces.append(value)
        return "".join(pieces)

    try:
        for key in templates:
            expand_key(key)
    except RecursionError:
        raise EnvResolveError("reference chain too deep to resolve") from None

    ordered_missing = tuple(sorted(missing))
    if strict and ordered_missing:
        raise MissingKeyError(ordered_missing)
    return Resolution(
        values=MappingProxyType(dict(sorted(resolved.items()))),
        sources=MappingProxyType(dict(sorted(sources.items()))),
        missing=ordered_missing,
    )
