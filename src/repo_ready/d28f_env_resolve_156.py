"""Resolve layered environment variable templates (variant d28f-156).

Layers are mappings of variable names to template strings; later layers
override earlier ones. Templates support:

- ``${NAME}``: the resolved value of ``NAME``;
- ``${NAME:-default}``: the value of ``NAME``, or ``default`` when ``NAME`` is
  unset or resolves to an empty string (the default may itself contain
  templates and is only expanded when used);
- ``$$``: a literal ``$``.

Any other ``$`` is kept literally. Self-referencing chains raise
``EnvCycleError``; references to unset variables without a default are
reported as ``MissingReference`` diagnostics, or raise ``EnvMissingError``
in strict mode. Results are sorted by name so output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for malformed variable names or templates."""


class EnvCycleError(EnvResolveError):
    """Raised when variables reference each other in a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("reference cycle: " + " -> ".join(cycle))


class EnvMissingError(EnvResolveError):
    """Raised in strict mode when references to unset variables remain."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        self.missing = missing
        details = ", ".join(f"{ref.name} (referenced by {ref.referenced_by})" for ref in missing)
        super().__init__("missing variables: " + details)


@dataclass(frozen=True, order=True)
class MissingReference:
    """A reference to ``name`` from the template of ``referenced_by``."""

    name: str
    referenced_by: str


@dataclass(frozen=True)
class Resolution:
    """Resolved values (sorted by name) and missing-reference diagnostics."""

    values: dict[str, str]
    missing: tuple[MissingReference, ...] = ()


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Return the raw templates of ``layers`` merged, later layers winning."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for name, template in layer.items():
            if not isinstance(name, str):
                raise TypeError(f"layer {index}: variable names must be strings, got {name!r}")
            if not _NAME_RE.fullmatch(name):
                raise EnvResolveError(f"layer {index}: invalid variable name {name!r}")
            if not isinstance(template, str):
                raise TypeError(f"layer {index}: value of {name} must be a string")
            merged[name] = template
    return merged


def resolve(layers: Sequence[Mapping[str, str]], *, strict: bool = False) -> Resolution:
    """Resolve every variable of the merged ``layers``.

    Missing references expand to an empty string and are listed in
    ``Resolution.missing``; with ``strict=True`` they raise ``EnvMissingError``
    listing all of them instead.
    """
    if not isinstance(strict, bool):
        raise TypeError("strict must be a bool")
    resolver = _Resolver(merge_layers(layers))
    values = {name: resolver.value(name) for name in sorted(resolver.templates)}
    missing = tuple(sorted(resolver.missing))
    if strict and missing:
        raise EnvMissingError(missing)
    return Resolution(values=values, missing=missing)


class _Resolver:
    def __init__(self, templates: dict[str, str]) -> None:
        self.templates = templates
        self.resolved: dict[str, str] = {}
        self.missing: set[MissingReference] = set()
        self.stack: list[str] = []

    def value(self, name: str) -> str:
        if name in self.resolved:
            return self.resolved[name]
        if name in self.stack:
            raise EnvCycleError((*self.stack[self.stack.index(name) :], name))
        self.stack.append(name)
        result = self.expand(self.templates[name], name)
        self.stack.pop()
        self.resolved[name] = result
        return result

    def expand(self, text: str, owner: str) -> str:
        parts: list[str] = []
        pos = 0
        while pos < len(text):
            dollar = text.find("$", pos)
            if dollar < 0:
                parts.append(text[pos:])
                break
            parts.append(text[pos:dollar])
            nxt = text[dollar + 1 : dollar + 2]
            if nxt == "$":
                parts.append("$")
                pos = dollar + 2
            elif nxt == "{":
                value, pos = self.reference(text, dollar + 2, owner)
                parts.append(value)
            else:
                parts.append("$")
                pos = dollar + 1
        return "".join(parts)

    def reference(self, text: str, start: int, owner: str) -> tuple[str, int]:
        """Expand the reference whose name starts at ``start``; return the end."""
        match = _NAME_RE.match(text, start)
        if match is None:
            raise EnvResolveError(f"{owner}: invalid reference at offset {start - 2}")
        name, pos = match.group(), match.end()
        if text.startswith("}", pos):
            if name in self.templates:
                return self.value(name), pos + 1
            self.missing.add(MissingReference(name, owner))
            return "", pos + 1
        if not text.startswith(":-", pos):
            raise EnvResolveError(f"{owner}: malformed reference to {name}")
        end = _closing_brace(text, pos + 2, owner)
        if name in self.templates:
            value = self.value(name)
            if value:
                return value, end + 1
        return self.expand(text[pos + 2 : end], owner), end + 1


def _closing_brace(text: str, start: int, owner: str) -> int:
    """Return the index of the ``}`` closing a default that begins at ``start``."""
    depth = 0
    pos = start
    while pos < len(text):
        if text.startswith("$$", pos):
            pos += 2
            continue
        if text.startswith("${", pos):
            depth += 1
            pos += 2
            continue
        if text[pos] == "}":
            if depth == 0:
                return pos
            depth -= 1
        pos += 1
    raise EnvResolveError(f"{owner}: unterminated reference")
