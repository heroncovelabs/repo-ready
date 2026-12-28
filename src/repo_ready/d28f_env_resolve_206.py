"""Resolve layered environment variable templates (variant d28f-206).

``resolve_env`` merges a sequence of layers (later layers override earlier
ones) and expands every value against the merged environment.  Supported
template syntax:

- ``${NAME}`` expands to the resolved value of ``NAME``;
- ``${NAME:-default}`` expands to ``default`` when ``NAME`` is unset or
  resolves to an empty string; ``default`` may itself contain templates;
- ``$$`` is a literal ``$``; any other ``$`` not followed by ``{`` is literal.

Variables that reference unset names (without a default) or that take part in
a reference cycle cannot be resolved.  Instead of raising, ``resolve_env``
reports them in the returned ``EnvResolution`` together with every missing
reference and detected cycle, all in a deterministic sorted order.  Malformed
input (wrong types, invalid names, malformed templates) raises
``EnvResolveError``; its messages name layers and keys but never values.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised when layers or templates are malformed."""


@dataclass(frozen=True)
class MissingReference:
    """``variable``'s template references ``reference``, which is not set."""

    variable: str
    reference: str


@dataclass(frozen=True)
class EnvResolution:
    """Outcome of resolving a set of layers.

    ``values`` holds every resolved variable, keyed in sorted order;
    ``unresolved`` lists the sorted names that could not be resolved;
    ``missing`` is sorted by variable, then reference; each cycle in
    ``cycles`` starts at its smallest name and the cycles are sorted.
    """

    values: dict[str, str]
    unresolved: tuple[str, ...]
    missing: tuple[MissingReference, ...]
    cycles: tuple[tuple[str, ...], ...]

    @property
    def ok(self) -> bool:
        """True when every variable resolved."""
        return not self.unresolved


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Segment, ...] | None


_Segment = str | _Ref


def resolve_env(layers: Sequence[Mapping[str, str]]) -> EnvResolution:
    """Merge ``layers`` (last wins) and resolve every template in the result."""
    templates = _merge(layers)
    resolver = _Resolver(templates)
    for name in sorted(templates):
        resolver.resolve(name)
    return EnvResolution(
        values={name: resolver.resolved[name] for name in sorted(resolver.resolved)},
        unresolved=tuple(sorted(resolver.failed)),
        missing=tuple(sorted(resolver.missing, key=lambda m: (m.variable, m.reference))),
        cycles=tuple(sorted(resolver.cycles)),
    )


def _merge(layers: Sequence[Mapping[str, str]]) -> dict[str, tuple[_Segment, ...]]:
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, tuple[_Segment, ...]] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping")
        for key, value in layer.items():
            if not isinstance(key, str) or not _NAME_RE.fullmatch(key):
                raise EnvResolveError(f"layer {index} has an invalid variable name")
            if not isinstance(value, str):
                raise EnvResolveError(f"layer {index} key {key!r} must have a string value")
            try:
                merged[key] = _parse(value)
            except EnvResolveError as exc:
                raise EnvResolveError(f"layer {index} key {key!r}: {exc}") from None
    return merged


def _parse(text: str) -> tuple[_Segment, ...]:
    segments, _ = _parse_segments(text, 0, nested=False)
    return segments


def _parse_segments(text: str, pos: int, *, nested: bool) -> tuple[tuple[_Segment, ...], int]:
    """Parse from ``pos``; when ``nested``, stop at (and return the index of) ``}``."""
    segments: list[_Segment] = []
    literal: list[str] = []
    while pos < len(text):
        if nested and text[pos] == "}":
            break
        if text.startswith("$$", pos):
            literal.append("$")
            pos += 2
        elif text.startswith("${", pos):
            if literal:
                segments.append("".join(literal))
                literal = []
            ref, pos = _parse_ref(text, pos + 2)
            segments.append(ref)
        else:
            literal.append(text[pos])
            pos += 1
    if nested and pos >= len(text):
        raise EnvResolveError("unterminated '${'")
    if literal:
        segments.append("".join(literal))
    return tuple(segments), pos


def _parse_ref(text: str, pos: int) -> tuple[_Ref, int]:
    match = _NAME_RE.match(text, pos)
    if match is None:
        if pos >= len(text):
            raise EnvResolveError("unterminated '${'")
        raise EnvResolveError("invalid variable name in '${...}'")
    name, end = match.group(), match.end()
    if text.startswith("}", end):
        return _Ref(name, None), end + 1
    if text.startswith(":-", end):
        default, close = _parse_segments(text, end + 2, nested=True)
        return _Ref(name, default), close + 1
    if end >= len(text):
        raise EnvResolveError("unterminated '${'")
    raise EnvResolveError("unsupported expansion syntax; expected '}' or ':-'")


class _Resolver:
    """Memoised depth-first resolution that records cycles and missing names."""

    def __init__(self, templates: dict[str, tuple[_Segment, ...]]) -> None:
        self.templates = templates
        self.resolved: dict[str, str] = {}
        self.failed: set[str] = set()
        self.missing: set[MissingReference] = set()
        self.cycles: set[tuple[str, ...]] = set()
        self._stack: list[str] = []

    def resolve(self, name: str) -> str | None:
        if name in self.resolved:
            return self.resolved[name]
        if name in self.failed:
            return None
        if name in self._stack:
            self._record_cycle(self._stack[self._stack.index(name) :])
            return None
        self._stack.append(name)
        value = self._render(self.templates[name], owner=name)
        self._stack.pop()
        if value is None:
            self.failed.add(name)
        else:
            self.resolved[name] = value
        return value

    def _render(self, segments: tuple[_Segment, ...], owner: str) -> str | None:
        # Every segment is rendered, even after a failure, so that all
        # diagnostics for ``owner`` are collected in one pass.
        parts: list[str] = []
        ok = True
        for segment in segments:
            rendered = segment if isinstance(segment, str) else self._expand(segment, owner)
            if rendered is None:
                ok = False
            else:
                parts.append(rendered)
        return "".join(parts) if ok else None

    def _expand(self, ref: _Ref, owner: str) -> str | None:
        if ref.name in self.templates:
            value = self.resolve(ref.name)
            if value is None or value or ref.default is None:
                return value
        elif ref.default is None:
            self.missing.add(MissingReference(owner, ref.name))
            return None
        return self._render(ref.default, owner)

    def _record_cycle(self, members: list[str]) -> None:
        start = members.index(min(members))
        self.cycles.add(tuple(members[start:] + members[:start]))
