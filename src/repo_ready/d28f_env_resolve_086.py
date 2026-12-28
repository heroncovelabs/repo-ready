"""Resolve layered environment variable templates (variant d28f-086).

``resolve_env`` merges a sequence of layers (later layers override earlier
ones) and expands references inside every value:

- ``${NAME}`` is replaced by the resolved value of ``NAME``;
- ``${NAME:-default}`` uses ``default`` when ``NAME`` is unset or empty, and
  the default may itself contain references;
- ``$$`` produces a literal ``$``; any other ``$`` is kept as-is.

Only the given layers are consulted, never ``os.environ``, so results are
deterministic.  References that form a cycle raise ``EnvCycleError``.
References to unset names without a default resolve to the empty string and
are reported in ``EnvResolution.missing`` (or raise ``MissingVariableError``
when ``strict=True``).  Error messages name keys and offsets only, never
values, so secrets are not leaked.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for invalid names, malformed templates and cycles."""


class EnvTemplateError(EnvResolveError):
    """Raised when a value contains a malformed ``${...}`` reference."""

    def __init__(self, key: str, offset: int, reason: str) -> None:
        super().__init__(f"{key}: {reason} at offset {offset}")
        self.key = key
        self.offset = offset


class EnvCycleError(EnvResolveError):
    """Raised when variables reference each other in a loop."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("reference cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True, order=True)
class MissingReference:
    """``key``'s value references ``name``, which is unset and has no default."""

    key: str
    name: str


class MissingVariableError(EnvResolveError):
    """Raised by ``resolve_env(..., strict=True)`` when references are missing."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        details = ", ".join(f"{m.key} -> {m.name}" for m in missing)
        super().__init__(f"missing variables: {details}")
        self.missing = missing


@dataclass(frozen=True)
class EnvResolution:
    """Resolved values sorted by key, plus every missing reference sorted."""

    values: Mapping[str, str]
    missing: tuple[MissingReference, ...]

    @property
    def ok(self) -> bool:
        return not self.missing


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Part, ...] | None


_Part = str | _Ref


def resolve_env(layers: Sequence[Mapping[str, str]], *, strict: bool = False) -> EnvResolution:
    """Merge ``layers`` and expand every value; see the module docstring."""
    merged = _merge_layers(layers)
    templates = {key: _parse(merged[key], key) for key in sorted(merged)}
    resolver = _Resolver(templates)
    values = {key: resolver.lookup(key) for key in templates}
    missing = tuple(sorted(resolver.missing))
    if strict and missing:
        raise MissingVariableError(missing)
    return EnvResolution(MappingProxyType(values), missing)


def _merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layer {index} has a non-string key")
            if not _NAME.fullmatch(key):
                raise EnvResolveError(f"layer {index} has invalid variable name {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"layer {index} value for {key} must be a string")
            merged[key] = value
    return merged


def _parse(text: str, key: str) -> tuple[_Part, ...]:
    parts, _ = _parse_until(text, key, 0, None)
    return parts


def _parse_until(text: str, key: str, pos: int, opened_at: int | None) -> tuple[tuple[_Part, ...], int]:
    """Parse from ``pos``; inside a default (``opened_at`` set) stop at ``}``."""
    parts: list[_Part] = []
    literal: list[str] = []
    i = pos
    while i < len(text):
        char = text[i]
        if opened_at is not None and char == "}":
            parts.extend(_flush(literal))
            return tuple(parts), i + 1
        if char == "$" and text.startswith("$$", i):
            literal.append("$")
            i += 2
            continue
        if char == "$" and text.startswith("${", i):
            parts.extend(_flush(literal))
            ref, i = _parse_ref(text, key, i)
            parts.append(ref)
            continue
        literal.append(char)
        i += 1
    if opened_at is not None:
        raise EnvTemplateError(key, opened_at, "unterminated '${'")
    parts.extend(_flush(literal))
    return tuple(parts), i


def _parse_ref(text: str, key: str, start: int) -> tuple[_Ref, int]:
    match = _NAME.match(text, start + 2)
    if match is None:
        raise EnvTemplateError(key, start + 2, "expected variable name after '${'")
    end = match.end()
    if text.startswith("}", end):
        return _Ref(match.group(), None), end + 1
    if text.startswith(":-", end):
        default, after = _parse_until(text, key, end + 2, start)
        return _Ref(match.group(), default), after
    if end == len(text):
        raise EnvTemplateError(key, start, "unterminated '${'")
    raise EnvTemplateError(key, end, "expected '}' or ':-'")


def _flush(literal: list[str]) -> list[str]:
    text = "".join(literal)
    literal.clear()
    return [text] if text else []


class _Resolver:
    def __init__(self, templates: Mapping[str, tuple[_Part, ...]]) -> None:
        self._templates = templates
        self._done: dict[str, str] = {}
        self._stack: list[str] = []
        self.missing: set[MissingReference] = set()

    def lookup(self, name: str) -> str:
        if name in self._done:
            return self._done[name]
        if name in self._stack:
            raise EnvCycleError(tuple(self._stack[self._stack.index(name) :]) + (name,))
        self._stack.append(name)
        value = self._render(self._templates[name], name)
        self._stack.pop()
        self._done[name] = value
        return value

    def _render(self, parts: tuple[_Part, ...], key: str) -> str:
        out: list[str] = []
        for part in parts:
            if isinstance(part, str):
                out.append(part)
                continue
            value = self.lookup(part.name) if part.name in self._templates else ""
            if not value and part.default is not None:
                value = self._render(part.default, key)
            elif part.name not in self._templates and part.default is None:
                self.missing.add(MissingReference(key, part.name))
            out.append(value)
        return "".join(out)
