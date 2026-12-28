"""Resolve layered environment variable templates.

``resolve_env`` merges a sequence of layers (later layers override earlier
ones) and expands every value's template references:

- ``${NAME}`` is replaced by the resolved value of ``NAME``;
- ``${NAME:-default}`` uses ``default`` when ``NAME`` is undefined or empty,
  and the default may itself contain references;
- ``$$`` is a literal ``$``; any other ``$`` is kept as-is.

Defaults are evaluated lazily, so a reference inside an unused default is
never resolved.  A chain of references that leads back to a key raises
``EnvCycleError`` naming the cycle.  References to undefined keys without a
default resolve to the empty string and are reported as ``MissingReference``
diagnostics (or raise ``EnvMissingError`` with ``strict=True``).  Results are
sorted by key so the same inputs always produce an identical
``EnvResolution``.  Error messages name keys and offsets, never values.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for invalid layers and unresolvable templates."""


class EnvTemplateError(EnvResolveError):
    """Raised when a value contains a malformed ``${...}`` reference."""

    def __init__(self, key: str, offset: int, reason: str) -> None:
        super().__init__(f"{key}: {reason} at offset {offset}")
        self.key = key
        self.offset = offset
        self.reason = reason


class EnvCycleError(EnvResolveError):
    """Raised when references form a cycle; ``cycle`` starts and ends on one key."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("reference cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True, order=True)
class MissingReference:
    """``name`` is referenced by the value of ``key`` but is not defined."""

    key: str
    name: str


class EnvMissingError(EnvResolveError):
    """Raised in strict mode when any reference is undefined and has no default."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        details = ", ".join(f"{m.key} -> {m.name}" for m in missing)
        super().__init__(f"undefined references: {details}")
        self.missing = missing


@dataclass(frozen=True)
class EnvResolution:
    """Resolved values as ``(key, value)`` pairs sorted by key, plus diagnostics."""

    values: tuple[tuple[str, str], ...]
    missing: tuple[MissingReference, ...]

    @property
    def ok(self) -> bool:
        return not self.missing

    def as_dict(self) -> dict[str, str]:
        return dict(self.values)


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Part, ...] | None


_Part = str | _Ref


def resolve_env(
    layers: Sequence[Mapping[str, str]], *, strict: bool = False
) -> EnvResolution:
    """Merge ``layers`` in order and expand every template reference."""
    merged = _merge(layers)
    parsed = {key: _parse(key, merged[key]) for key in sorted(merged)}
    resolver = _Resolver(parsed)
    values = tuple((key, resolver.value_of(key)) for key in parsed)
    missing = tuple(sorted(resolver.missing))
    if strict and missing:
        raise EnvMissingError(missing)
    return EnvResolution(values, missing)


def _merge(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layer {index} has a non-string key")
            if not _NAME_RE.fullmatch(key):
                raise EnvResolveError(f"layer {index} has invalid key {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"layer {index} value for {key} must be a string")
            merged[key] = value
    return merged


def _parse(key: str, text: str) -> tuple[_Part, ...]:
    parts, _ = _parse_sequence(key, text, 0, nested=False)
    return parts


def _parse_sequence(
    key: str, text: str, pos: int, *, nested: bool
) -> tuple[tuple[_Part, ...], int]:
    """Parse from ``pos`` to the end (or, if ``nested``, to an unconsumed ``}``)."""
    parts: list[_Part] = []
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
                parts.append("".join(literal))
                literal = []
            ref, pos = _parse_ref(key, text, pos)
            parts.append(ref)
        else:
            literal.append(char)
            pos += 1
    else:
        if nested:
            raise EnvTemplateError(key, pos, "unterminated reference")
    if literal:
        parts.append("".join(literal))
    return tuple(parts), pos


def _parse_ref(key: str, text: str, start: int) -> tuple[_Ref, int]:
    """Parse a ``${...}`` reference starting at ``start``; return it and the end."""
    match = _NAME_RE.match(text, start + 2)
    if match is None:
        raise EnvTemplateError(key, start, "invalid variable name")
    name, pos = match.group(), match.end()
    if text.startswith("}", pos):
        return _Ref(name, None), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse_sequence(key, text, pos + 2, nested=True)
        return _Ref(name, default), pos + 1
    if pos == len(text):
        raise EnvTemplateError(key, start, "unterminated reference")
    raise EnvTemplateError(key, pos, "expected '}' or ':-'")


class _Resolver:
    def __init__(self, parsed: Mapping[str, tuple[_Part, ...]]) -> None:
        self.parsed = parsed
        self.resolved: dict[str, str] = {}
        self.missing: set[MissingReference] = set()
        self.stack: list[str] = []

    def value_of(self, key: str) -> str:
        if key in self.resolved:
            return self.resolved[key]
        if key in self.stack:
            raise EnvCycleError((*self.stack[self.stack.index(key) :], key))
        self.stack.append(key)
        value = self.render(key, self.parsed[key])
        self.stack.pop()
        self.resolved[key] = value
        return value

    def render(self, key: str, parts: tuple[_Part, ...]) -> str:
        out: list[str] = []
        for part in parts:
            if isinstance(part, str):
                out.append(part)
                continue
            value = self.value_of(part.name) if part.name in self.parsed else None
            if part.default is not None and not value:
                value = self.render(key, part.default)
            elif value is None:
                self.missing.add(MissingReference(key, part.name))
                value = ""
            out.append(value)
        return "".join(out)
