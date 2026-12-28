"""Resolve layered environment variable templates (variant d28f-016).

Layers are mappings of variable names to template strings; later layers
override earlier ones.  Templates support three constructs:

* ``${NAME}`` -- the resolved value of ``NAME``;
* ``${NAME:-default}`` -- the value of ``NAME`` or, when it is unset or empty,
  ``default`` (which may itself contain references and is only expanded when
  used);
* ``$$`` -- a literal ``$``.

Any other ``$`` is kept literally.  Invalid inputs and malformed templates
raise :class:`EnvResolveError`.  A reference to an unset variable without a
default expands to the empty string and is reported in
:attr:`ResolveResult.missing`.  Variables that take part in, or depend on, a
reference cycle are left out of :attr:`ResolveResult.values` and each cycle is
reported in :attr:`ResolveResult.cycles`.  All output is sorted so results are
deterministic regardless of input ordering.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "MAX_DEPTH",
    "EnvResolveError",
    "MissingKey",
    "ResolveResult",
    "merge_layers",
    "resolve",
]

MAX_DEPTH = 100
"""Longest chain of variable references that :func:`resolve` will follow."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class EnvResolveError(ValueError):
    """Raised for invalid input, malformed templates, or strict-mode failures."""


@dataclass(frozen=True)
class MissingKey:
    """A reference to an unset variable that had no default."""

    name: str
    referenced_by: str


@dataclass(frozen=True)
class ResolveResult:
    """Resolved values plus diagnostics, all in sorted order."""

    values: dict[str, str]
    missing: tuple[MissingKey, ...]
    cycles: tuple[tuple[str, ...], ...]

    @property
    def ok(self) -> bool:
        """True when every reference was resolved without diagnostics."""
        return not self.missing and not self.cycles


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Node, ...] | None


_Node = str | _Ref


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Merge ``layers`` (later wins) into a name-sorted dict of raw templates."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvResolveError(f"layers must be a sequence of mappings, got {type(layers).__name__}")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for name, value in layer.items():
            if not isinstance(name, str) or not _NAME_RE.match(name):
                raise EnvResolveError(f"layer {index}: invalid variable name {name!r}")
            if not isinstance(value, str):
                raise EnvResolveError(
                    f"layer {index}: value of {name} must be a string, got {type(value).__name__}"
                )
            merged[name] = value
    return dict(sorted(merged.items()))


def resolve(layers: Sequence[Mapping[str, str]], *, strict: bool = False) -> ResolveResult:
    """Merge ``layers`` and expand every template.

    With ``strict=True`` any missing key or cycle raises :class:`EnvResolveError`
    instead of being returned as a diagnostic.
    """
    if not isinstance(strict, bool):
        raise EnvResolveError(f"strict must be a bool, got {type(strict).__name__}")
    templates = {name: _parse(name, text) for name, text in merge_layers(layers).items()}
    resolver = _Resolver(templates)
    values: dict[str, str] = {}
    for name in templates:
        value = resolver.value_of(name)
        if value is not None:
            values[name] = value
    result = ResolveResult(
        values=values,
        missing=tuple(sorted(resolver.missing, key=lambda key: (key.name, key.referenced_by))),
        cycles=tuple(sorted(resolver.cycles)),
    )
    if strict and not result.ok:
        raise EnvResolveError(_describe(result))
    return result


def _parse(owner: str, text: str) -> tuple[_Node, ...]:
    nodes, _ = _parse_nodes(owner, text, 0, nested=False)
    return nodes


def _parse_nodes(owner: str, text: str, pos: int, *, nested: bool) -> tuple[tuple[_Node, ...], int]:
    """Parse literals and references from ``pos``; nested parsing stops at ``}``."""
    nodes: list[_Node] = []
    literal: list[str] = []
    while pos < len(text):
        if nested and text[pos] == "}":
            break
        if text.startswith("$$", pos):
            literal.append("$")
            pos += 2
        elif text.startswith("${", pos):
            if literal:
                nodes.append("".join(literal))
                literal = []
            ref, pos = _parse_ref(owner, text, pos + 2)
            nodes.append(ref)
        else:
            literal.append(text[pos])
            pos += 1
    else:
        if nested:
            raise EnvResolveError(f"{owner}: unterminated '${{' in {text!r}")
    if literal:
        nodes.append("".join(literal))
    return tuple(nodes), pos


def _parse_ref(owner: str, text: str, pos: int) -> tuple[_Ref, int]:
    """Parse ``NAME}`` or ``NAME:-default}`` starting just after ``${``."""
    start = pos
    while pos < len(text) and text[pos] not in "}:":
        pos += 1
    name = text[start:pos]
    if not _NAME_RE.match(name):
        raise EnvResolveError(f"{owner}: invalid reference name {name!r} in {text!r}")
    default: tuple[_Node, ...] | None = None
    if text.startswith(":-", pos):
        default, pos = _parse_nodes(owner, text, pos + 2, nested=True)
    elif not text.startswith("}", pos):
        raise EnvResolveError(f"{owner}: expected '}}' or ':-' after {name!r} in {text!r}")
    return _Ref(name, default), pos + 1


class _Resolver:
    """Memoised depth-first expansion that records missing keys and cycles."""

    def __init__(self, templates: dict[str, tuple[_Node, ...]]) -> None:
        self._templates = templates
        self._resolved: dict[str, str | None] = {}
        self._stack: list[str] = []
        self.missing: set[MissingKey] = set()
        self.cycles: set[tuple[str, ...]] = set()

    def value_of(self, name: str) -> str | None:
        """Return the expansion of ``name``, or None if it hits a cycle."""
        if name in self._resolved:
            return self._resolved[name]
        if name in self._stack:
            self.cycles.add(_canonical_cycle(self._stack[self._stack.index(name):]))
            return None
        if len(self._stack) >= MAX_DEPTH:
            raise EnvResolveError(f"reference chain deeper than {MAX_DEPTH} at {name}")
        self._stack.append(name)
        value = self._expand(self._templates[name], name)
        self._stack.pop()
        self._resolved[name] = value
        return value

    def _expand(self, nodes: tuple[_Node, ...], owner: str) -> str | None:
        parts: list[str] = []
        blocked = False
        for node in nodes:
            value = node if isinstance(node, str) else self._lookup(node, owner)
            if value is None:
                blocked = True
            else:
                parts.append(value)
        return None if blocked else "".join(parts)

    def _lookup(self, ref: _Ref, owner: str) -> str | None:
        if ref.name in self._templates:
            value = self.value_of(ref.name)
            if value is None or value or ref.default is None:
                return value
        elif ref.default is None:
            self.missing.add(MissingKey(ref.name, owner))
            return ""
        return self._expand(ref.default, owner)


def _canonical_cycle(cycle: list[str]) -> tuple[str, ...]:
    """Rotate ``cycle`` so its smallest name comes first."""
    start = cycle.index(min(cycle))
    return tuple(cycle[start:] + cycle[:start])


def _describe(result: ResolveResult) -> str:
    problems = [f"missing {key.name} (referenced by {key.referenced_by})" for key in result.missing]
    problems += ["cycle " + " -> ".join(cycle + cycle[:1]) for cycle in result.cycles]
    return "unresolved environment: " + "; ".join(problems)
