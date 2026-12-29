"""Resolve layered environment variable templates.

Templates support two reference forms:

- ``${NAME}`` - the value of ``NAME``; an error if ``NAME`` is not defined.
- ``${NAME:-default}`` - the value of ``NAME`` when it is defined and non-empty,
  otherwise ``default``.  Defaults are literal text: nested references are
  rejected as malformed.

Layers are ordered from lowest to highest precedence; a key in a later layer
overrides the same key in an earlier one.  Referenced values are expanded
recursively.  A reference cycle raises :class:`EnvCycleError` carrying the
reference path, and unresolvable references are collected and raised together
as :class:`EnvMissingKeyError`.

The module is pure: it performs no environment or filesystem access, and
:func:`resolve_env` returns its keys in sorted order.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "EnvCycleError",
    "EnvMalformedError",
    "EnvMissingKeyError",
    "EnvResolveError",
    "resolve_env",
    "resolve_template",
]

_NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
_NAME_RE = re.compile(_NAME_PATTERN)
_REF_RE = re.compile(r"\$\{(" + _NAME_PATTERN + r")(?::-([^}]*))?\}")


class EnvResolveError(ValueError):
    """Base class for every env_resolve failure."""


class EnvMalformedError(EnvResolveError):
    """A template reference or a layer key is syntactically invalid."""


class EnvCycleError(EnvResolveError):
    """A key references itself, directly or through other keys."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cyclic environment reference: " + " -> ".join(cycle))


class EnvMissingKeyError(EnvResolveError):
    """One or more referenced keys are undefined and have no default."""

    def __init__(self, missing: tuple[str, ...]) -> None:
        self.missing = missing
        super().__init__("missing environment keys: " + ", ".join(missing))


@dataclass(frozen=True)
class _Ref:
    name: str
    default: str | None


def _tokenize(template: str) -> list[str | _Ref]:
    tokens: list[str | _Ref] = []
    pos = 0
    while True:
        start = template.find("${", pos)
        if start == -1:
            tokens.append(template[pos:])
            return tokens
        tokens.append(template[pos:start])
        match = _REF_RE.match(template, start)
        if match is None:
            raise EnvMalformedError(f"malformed reference at offset {start}")
        name, default = match.group(1), match.group(2)
        if default is not None and "${" in default:
            raise EnvMalformedError(f"nested reference in default of {name} at offset {start}")
        tokens.append(_Ref(name, default))
        pos = match.end()


def _merge(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layer {index} key must be str, not {type(key).__name__}")
            if _NAME_RE.fullmatch(key) is None:
                raise EnvMalformedError(f"layer {index} has invalid key {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"value of {key} in layer {index} must be str")
            merged[key] = value
    return merged


class _Resolver:
    def __init__(self, merged: dict[str, str]) -> None:
        self._merged = merged
        self._cache: dict[str, str] = {}
        self._stack: list[str] = []
        self._missing: set[str] = set()

    def expand(self, template: str) -> str:
        parts: list[str] = []
        for token in _tokenize(template):
            if isinstance(token, str):
                parts.append(token)
            elif token.default is not None and self._merged.get(token.name, "") == "":
                parts.append(token.default)
            elif token.name in self._merged:
                parts.append(self.lookup(token.name))
            else:
                self._missing.add(token.name)
        return "".join(parts)

    def lookup(self, name: str) -> str:
        cached = self._cache.get(name)
        if cached is not None:
            return cached
        if name in self._stack:
            start = self._stack.index(name)
            raise EnvCycleError(tuple(self._stack[start:]) + (name,))
        self._stack.append(name)
        try:
            value = self.expand(self._merged[name])
        finally:
            self._stack.pop()
        self._cache[name] = value
        return value

    def raise_if_missing(self) -> None:
        if self._missing:
            raise EnvMissingKeyError(tuple(sorted(self._missing)))


def resolve_template(template: str, layers: Sequence[Mapping[str, str]]) -> str:
    """Expand every reference in ``template`` against the merged ``layers``."""
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    resolver = _Resolver(_merge(layers))
    result = resolver.expand(template)
    resolver.raise_if_missing()
    return result


def resolve_env(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Merge ``layers`` and expand every value; keys are returned sorted."""
    merged = _merge(layers)
    resolver = _Resolver(merged)
    resolved: dict[str, str] = {}
    for name in sorted(merged):
        resolved[name] = resolver.lookup(name)
    resolver.raise_if_missing()
    return resolved
