"""Resolve layered environment variable templates (variant d30a-166).

``resolve_env`` merges a sequence of layers (mappings of variable name to
template string), later layers overriding earlier ones, and expands every
template against the merged view.  The template syntax is:

- ``${NAME}`` -- the resolved value of ``NAME``;
- ``${NAME:-default}`` -- the value of ``NAME``, or ``default`` when ``NAME`` is
  unset or empty; ``default`` may itself contain templates;
- ``$$`` -- a literal ``$``.

Any other use of ``$``, an unterminated ``${``, an invalid name or an unknown
operator is malformed and rejected, in every layer, even when the value is
later overridden.  Names must match ``[A-Za-z_][A-Za-z0-9_]*``.

Reference cycles raise ``EnvResolveError`` naming the cycle.  References to
unset variables without a default expand to the empty string and are reported
in ``ResolveResult.missing``; with ``strict=True`` they raise instead.  Keys are
resolved in sorted order so the same inputs always produce the same result.
Error messages name layers and keys, never values.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

MAX_DEPTH = 100

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for invalid input, malformed templates, cycles or strict misses."""


@dataclass(frozen=True)
class MissingKey:
    """An unset variable referenced without a default."""

    name: str
    referenced_by: tuple[str, ...]


@dataclass(frozen=True)
class ResolveResult:
    """Resolved values and missing-key diagnostics, both sorted by name."""

    values: tuple[tuple[str, str], ...]
    missing: tuple[MissingKey, ...]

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


def resolve_env(layers: Sequence[Mapping[str, str]], *, strict: bool = False) -> ResolveResult:
    """Merge ``layers`` (later wins) and expand all templates."""
    if not isinstance(strict, bool):
        raise EnvResolveError("strict must be a bool")
    if not isinstance(layers, (list, tuple)):
        raise EnvResolveError("layers must be a list or tuple of mappings")
    templates: dict[str, tuple[_Part, ...]] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping")
        for name, value in layer.items():
            where = f"layer {index} key {name!r}"
            if not isinstance(name, str) or not _NAME.fullmatch(name):
                raise EnvResolveError(f"layer {index} has an invalid variable name: {name!r}")
            if not isinstance(value, str):
                raise EnvResolveError(f"{where}: value must be a string")
            templates[name] = _parse_template(value, where)

    resolver = _Resolver(templates)
    values = tuple((name, resolver.value(name)) for name in sorted(templates))
    missing = tuple(
        MissingKey(name, tuple(sorted(owners))) for name, owners in sorted(resolver.missing.items())
    )
    if strict and missing:
        detail = "; ".join(f"{m.name} (referenced by {', '.join(m.referenced_by)})" for m in missing)
        raise EnvResolveError(f"missing keys: {detail}")
    return ResolveResult(values, missing)


def _parse_template(text: str, where: str) -> tuple[_Part, ...]:
    parts, pos = _parse_parts(text, 0, where, depth=0)
    if pos != len(text):
        raise EnvResolveError(f"{where}: malformed template")
    return parts


def _parse_parts(text: str, pos: int, where: str, depth: int) -> tuple[tuple[_Part, ...], int]:
    """Parse until end of text, or until an unmatched ``}`` inside a default."""
    parts: list[_Part] = []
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
            raise EnvResolveError(f"{where}: '$' must be followed by '{{' or '$'")
        if literal:
            parts.append("".join(literal))
            literal = []
        ref, pos = _parse_ref(text, pos + 2, where, depth)
        parts.append(ref)
    if literal:
        parts.append("".join(literal))
    return tuple(parts), pos


def _parse_ref(text: str, pos: int, where: str, depth: int) -> tuple[_Ref, int]:
    """Parse a reference whose ``${`` ends just before ``pos``."""
    if depth >= MAX_DEPTH:
        raise EnvResolveError(f"{where}: defaults nested deeper than {MAX_DEPTH}")
    match = _NAME.match(text, pos)
    if match is None:
        raise EnvResolveError(f"{where}: invalid or empty name in '${{...}}'")
    name, pos = match.group(), match.end()
    if text.startswith("}", pos):
        return _Ref(name, None), pos + 1
    if not text.startswith(":-", pos):
        raise EnvResolveError(f"{where}: expected '}}' or ':-' after {name!r}")
    default, pos = _parse_parts(text, pos + 2, where, depth + 1)
    if not text.startswith("}", pos):
        raise EnvResolveError(f"{where}: unterminated '${{'")
    return _Ref(name, default), pos + 1


class _Resolver:
    def __init__(self, templates: dict[str, tuple[_Part, ...]]) -> None:
        self._templates = templates
        self._resolved: dict[str, str] = {}
        self._stack: list[str] = []
        self.missing: dict[str, set[str]] = {}

    def value(self, name: str) -> str:
        if name in self._resolved:
            return self._resolved[name]
        if name in self._stack:
            cycle = self._stack[self._stack.index(name) :] + [name]
            raise EnvResolveError(f"cycle detected: {' -> '.join(cycle)}")
        if len(self._stack) >= MAX_DEPTH:
            raise EnvResolveError(f"reference chain deeper than {MAX_DEPTH}")
        self._stack.append(name)
        result = self._render(self._templates[name], name)
        self._stack.pop()
        self._resolved[name] = result
        return result

    def _render(self, parts: tuple[_Part, ...], owner: str) -> str:
        out: list[str] = []
        for part in parts:
            if isinstance(part, str):
                out.append(part)
                continue
            if part.name in self._templates:
                value = self.value(part.name)
                if value or part.default is None:
                    out.append(value)
                    continue
            elif part.default is None:
                self.missing.setdefault(part.name, set()).add(owner)
                continue
            out.append(self._render(part.default, owner))
        return "".join(out)
