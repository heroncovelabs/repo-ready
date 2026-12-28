"""Resolve layered environment variable templates (variant d28f-246).

``resolve_env`` merges a sequence of layers (mappings of variable name to
template string; later layers override earlier ones) and expands every
template against the merged result.  Supported syntax:

- ``${NAME}`` expands to the resolved value of ``NAME``;
- ``${NAME:-default}`` expands to ``default`` when ``NAME`` is undefined or
  resolves to the empty string; ``default`` may itself contain references;
- ``$$`` is a literal ``$``; any other ``$`` is kept as-is.

Resolution never raises for undefined references or reference cycles.
Instead the returned ``EnvResolution`` lists every missing reference, every
cycle, and every variable that could not be resolved (including those that
depend on a failing variable).  All diagnostics are sorted so the same inputs
always produce an identical result.  Malformed input (non-string keys or
values, invalid names, unterminated or empty references) raises
``EnvResolveError``; messages name the layer and key but never the value.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for malformed layers or templates, or by ``EnvResolution.require``."""


@dataclass(frozen=True)
class MissingReference:
    """``variable``'s template references the undefined ``reference``."""

    variable: str
    reference: str


@dataclass(frozen=True)
class EnvResolution:
    """Outcome of resolving a set of layers.

    ``values`` holds every successfully resolved variable, keyed in sorted
    order.  ``missing`` is sorted by variable then reference; each cycle in
    ``cycles`` starts at its smallest name and the cycles are sorted;
    ``unresolved`` is the sorted names of all variables missing from
    ``values``.
    """

    values: dict[str, str]
    missing: tuple[MissingReference, ...]
    cycles: tuple[tuple[str, ...], ...]
    unresolved: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """True when every variable resolved."""
        return not self.unresolved

    def require(self) -> dict[str, str]:
        """Return ``values``, or raise ``EnvResolveError`` describing failures."""
        if self.ok:
            return dict(self.values)
        problems = [f"unresolved variables: {', '.join(self.unresolved)}"]
        if self.missing:
            refs = ", ".join(f"{m.variable} -> {m.reference}" for m in self.missing)
            problems.append(f"missing references: {refs}")
        if self.cycles:
            loops = ", ".join(" -> ".join((*c, c[0])) for c in self.cycles)
            problems.append(f"cycles: {loops}")
        raise EnvResolveError("; ".join(problems))


@dataclass(frozen=True)
class _Reference:
    name: str
    default: tuple[_Part, ...] | None


_Part = str | _Reference


def resolve_env(layers: Sequence[Mapping[str, str]]) -> EnvResolution:
    """Merge ``layers`` (later wins) and expand every template."""
    templates = _merge(layers)
    resolver = _Resolver(templates)
    for name in sorted(templates):
        resolver.resolve(name)
    return EnvResolution(
        values={name: resolver.resolved[name] for name in sorted(resolver.resolved)},
        missing=tuple(
            sorted(resolver.missing, key=lambda m: (m.variable, m.reference))
        ),
        cycles=tuple(sorted(resolver.cycles)),
        unresolved=tuple(sorted(resolver.failed)),
    )


def _merge(layers: Sequence[Mapping[str, str]]) -> dict[str, tuple[_Part, ...]]:
    """Validate ``layers`` and return the parsed template of each variable."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    templates: dict[str, tuple[_Part, ...]] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} is not a mapping")
        for key, value in layer.items():
            if not isinstance(key, str) or not _NAME.fullmatch(key):
                raise EnvResolveError(
                    f"layer {index} has an invalid variable name: {key!r}"
                )
            if not isinstance(value, str):
                raise EnvResolveError(f"layer {index} value for {key} is not a string")
            try:
                templates[key] = _parse(value, 0, nested=False)[0]
            except EnvResolveError as exc:
                raise EnvResolveError(f"layer {index} value for {key}: {exc}") from None
    return templates


def _parse(text: str, pos: int, nested: bool) -> tuple[tuple[_Part, ...], int]:
    """Parse ``text`` from ``pos``; a nested default ends at its closing brace."""
    parts: list[_Part] = []
    literal: list[str] = []

    def flush() -> None:
        if literal:
            parts.append("".join(literal))
            literal.clear()

    while pos < len(text):
        if nested and text[pos] == "}":
            flush()
            return tuple(parts), pos + 1
        if text.startswith("$$", pos):
            literal.append("$")
            pos += 2
        elif text.startswith("${", pos):
            match = _NAME.match(text, pos + 2)
            if match is None:
                raise EnvResolveError(f"invalid reference at offset {pos}")
            name, pos = match.group(), match.end()
            if text.startswith("}", pos):
                default, pos = None, pos + 1
            elif text.startswith(":-", pos):
                default, pos = _parse(text, pos + 2, nested=True)
            else:
                raise EnvResolveError(f"malformed reference to {name}")
            flush()
            parts.append(_Reference(name, default))
        else:
            literal.append(text[pos])
            pos += 1
    if nested:
        raise EnvResolveError("unterminated reference")
    flush()
    return tuple(parts), pos


class _Resolver:
    """Depth-first expansion that records missing references and cycles."""

    def __init__(self, templates: dict[str, tuple[_Part, ...]]) -> None:
        self.templates = templates
        self.resolved: dict[str, str] = {}
        self.failed: set[str] = set()
        self.missing: set[MissingReference] = set()
        self.cycles: set[tuple[str, ...]] = set()
        self._stack: list[str] = []

    def resolve(self, name: str) -> str | None:
        """Resolved value of a defined variable, or ``None`` if it fails."""
        if name in self.resolved:
            return self.resolved[name]
        if name in self.failed:
            return None
        if name in self._stack:
            self.cycles.add(_rotate(self._stack[self._stack.index(name) :]))
            return None
        self._stack.append(name)
        value = self._render(name, self.templates[name])
        self._stack.pop()
        if value is None:
            self.failed.add(name)
        else:
            self.resolved[name] = value
        return value

    def _render(self, owner: str, parts: tuple[_Part, ...]) -> str | None:
        # Expand every part even after a failure so all diagnostics are found.
        pieces: list[str] = []
        ok = True
        for part in parts:
            value = part if isinstance(part, str) else self._lookup(owner, part)
            if value is None:
                ok = False
            else:
                pieces.append(value)
        return "".join(pieces) if ok else None

    def _lookup(self, owner: str, ref: _Reference) -> str | None:
        if ref.name in self.templates:
            value = self.resolve(ref.name)
            if value != "" or ref.default is None:
                return value
        elif ref.default is None:
            self.missing.add(MissingReference(owner, ref.name))
            return None
        return self._render(owner, ref.default)


def _rotate(cycle: list[str]) -> tuple[str, ...]:
    """Rotate ``cycle`` to start at its smallest name."""
    start = cycle.index(min(cycle))
    return tuple(cycle[start:] + cycle[:start])
