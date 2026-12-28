"""Resolve layered environment variable templates (variant d28f-056).

``resolve_layers`` merges a sequence of ``{NAME: template}`` layers, where
later layers override earlier ones, and expands every template:

- ``${NAME}`` is replaced by the resolved value of ``NAME``;
- ``${NAME:-default}`` uses ``default`` when ``NAME`` is unset or empty, and
  ``default`` may itself contain references (it is only expanded when used);
- ``$$`` is a literal ``$``; any other ``$`` is kept as is.

A default cannot contain a literal ``}``.  References between variables are
followed recursively; a reference cycle raises :class:`EnvCycleError` with
the offending path.  A reference to an unset name without a default expands
to the empty string and is reported in :attr:`EnvResolution.missing`, or
raises :class:`EnvMissingKeyError` when ``strict=True``.  Variables are
resolved in sorted name order, so results and errors are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for malformed names or templates."""


class EnvCycleError(EnvResolveError):
    """Raised when variables reference each other in a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("reference cycle: " + " -> ".join(cycle))
        self.cycle = cycle


class EnvMissingKeyError(EnvResolveError):
    """Raised in strict mode when a referenced variable is unset."""

    def __init__(self, missing: tuple[MissingKey, ...]) -> None:
        details = "; ".join(f"{item.name} (referenced by {', '.join(item.referenced_by)})" for item in missing)
        super().__init__("missing variables: " + details)
        self.missing = missing


@dataclass(frozen=True)
class MissingKey:
    """An unset variable referenced without a default, and who referenced it."""

    name: str
    referenced_by: tuple[str, ...]


@dataclass(frozen=True)
class EnvResolution:
    """Resolved values (sorted by name) and missing-key diagnostics."""

    values: dict[str, str]
    missing: tuple[MissingKey, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when no referenced variable was missing."""
        return not self.missing


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Node, ...] | None


_Node = Union[str, _Ref]


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Merge ``layers`` (later wins) into a dict sorted by variable name."""
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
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
    return dict(sorted(merged.items()))


def resolve_layers(layers: Sequence[Mapping[str, str]], *, strict: bool = False) -> EnvResolution:
    """Merge ``layers`` and expand every template; see the module docstring."""
    if not isinstance(strict, bool):
        raise TypeError("strict must be a bool")
    env = merge_layers(layers)
    parsed = {name: _parse_template(name, template) for name, template in env.items()}
    resolver = _Resolver(parsed)
    values = {name: resolver.value(name) for name in parsed}
    missing = tuple(
        MissingKey(name, tuple(sorted(owners))) for name, owners in sorted(resolver.missing.items())
    )
    if strict and missing:
        raise EnvMissingKeyError(missing)
    return EnvResolution(values=values, missing=missing)


def _parse_template(owner: str, template: str) -> tuple[_Node, ...]:
    return _parse(owner, template, 0, nested=False)[0]


def _parse(owner: str, template: str, pos: int, *, nested: bool) -> tuple[tuple[_Node, ...], int]:
    nodes: list[_Node] = []
    text: list[str] = []
    while pos < len(template):
        char = template[pos]
        if nested and char == "}":
            break
        if char == "$" and template.startswith("$$", pos):
            text.append("$")
            pos += 2
            continue
        if char == "$" and template.startswith("${", pos):
            match = _NAME_RE.match(template, pos + 2)
            if not match:
                raise EnvResolveError(f"{owner}: invalid reference at offset {pos}")
            default: tuple[_Node, ...] | None = None
            end = match.end()
            if template.startswith(":-", end):
                default, end = _parse(owner, template, end + 2, nested=True)
            if not template.startswith("}", end):
                raise EnvResolveError(f"{owner}: unterminated reference at offset {pos}")
            if text:
                nodes.append("".join(text))
                text = []
            nodes.append(_Ref(match.group(), default))
            pos = end + 1
            continue
        text.append(char)
        pos += 1
    if text:
        nodes.append("".join(text))
    return tuple(nodes), pos


class _Resolver:
    def __init__(self, parsed: Mapping[str, tuple[_Node, ...]]) -> None:
        self._parsed = parsed
        self._done: dict[str, str] = {}
        self._stack: list[str] = []
        self.missing: dict[str, set[str]] = {}

    def value(self, name: str) -> str:
        if name in self._done:
            return self._done[name]
        if name in self._stack:
            raise EnvCycleError(tuple(self._stack[self._stack.index(name) :]) + (name,))
        self._stack.append(name)
        result = self._render(name, self._parsed[name])
        self._stack.pop()
        self._done[name] = result
        return result

    def _render(self, owner: str, nodes: tuple[_Node, ...]) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, str):
                parts.append(node)
                continue
            value = self.value(node.name) if node.name in self._parsed else None
            if node.default is not None and not value:
                parts.append(self._render(owner, node.default))
            elif value is not None:
                parts.append(value)
            else:
                self.missing.setdefault(node.name, set()).add(owner)
        return "".join(parts)
