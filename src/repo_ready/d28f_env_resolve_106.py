"""Resolve layered environment variable templates.

``resolve_env`` merges an ordered sequence of layers (later layers override
earlier ones) and expands ``${NAME}`` and ``${NAME:-default}`` references in
every value against the merged view.  ``$$`` yields a literal ``$``; a ``$``
followed by anything other than ``{`` or ``$`` is kept as-is.  A default is
used when the referenced name is defined in no layer or resolves to an empty
string (shell ``:-`` semantics); it is expanded only when needed and may
itself contain references.  A name referring to itself is a cycle, not a
reference to the value in a lower layer.

Problems in the data are reported rather than raised: a reference to a name
defined in no layer and without a default becomes a ``MissingReference``,
reference cycles are listed in ``ResolveResult.cycles``, and every name that
cannot be resolved, directly or through a dependency, is listed in
``ResolveResult.unresolved`` and left out of ``values``.  All result
collections are sorted, so identical inputs give identical results.

Malformed input (layers that are not a sequence of mappings, invalid names,
non-string values, malformed templates) raises ``EnvResolveError``.  Messages
name the layer and key involved but never echo values, which may be secrets.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for malformed layers, names, values or templates, or by ``raise_for_issues``."""


@dataclass(frozen=True, order=True)
class MissingReference:
    """The value of ``name`` references ``reference``, which no layer defines."""

    name: str
    reference: str


@dataclass(frozen=True)
class ResolveResult:
    """Outcome of resolving every name defined in the merged layers.

    ``values`` maps each resolved name to its expanded value, in name order;
    ``missing`` is sorted by name, then reference; each cycle starts at its
    smallest name and lists names in reference order, and ``cycles`` is sorted;
    ``unresolved`` is the sorted list of names absent from ``values``.
    """

    values: dict[str, str]
    missing: tuple[MissingReference, ...]
    cycles: tuple[tuple[str, ...], ...]
    unresolved: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.unresolved

    def raise_for_issues(self) -> None:
        """Raise ``EnvResolveError`` describing every missing reference and cycle."""
        if self.ok:
            return
        problems = [f"{m.name} references undefined {m.reference}" for m in self.missing]
        problems += ["cycle " + " -> ".join(cycle + cycle[:1]) for cycle in self.cycles]
        raise EnvResolveError("unresolved environment: " + "; ".join(problems))


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Part, ...] | None


_Part = str | _Ref


def resolve_env(layers: Sequence[Mapping[str, str]]) -> ResolveResult:
    """Merge ``layers`` (lowest precedence first) and expand every value."""
    merged = _merge(layers)
    templates = {
        name: _parse_template(text, f"layers[{index}] key {name!r}")
        for name, (index, text) in merged.items()
    }
    resolver = _Resolver(templates)
    for name in sorted(templates):
        resolver.resolve(name)
    return resolver.result()


def _merge(layers: Sequence[Mapping[str, str]]) -> dict[str, tuple[int, str]]:
    """Return each name's winning value together with the index of its layer."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, tuple[int, str]] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layers[{index}] must be a mapping, got {type(layer).__name__}")
        for name, text in layer.items():
            if not isinstance(name, str) or not _NAME.fullmatch(name):
                raise EnvResolveError(f"layers[{index}] has invalid variable name {name!r}")
            if not isinstance(text, str):
                raise EnvResolveError(
                    f"layers[{index}] key {name!r} must be a str, got {type(text).__name__}"
                )
            merged[name] = (index, text)
    return merged


def _parse_template(text: str, where: str) -> tuple[_Part, ...]:
    parts, _ = _parse_parts(text, 0, where, in_default=False)
    return parts


def _parse_parts(text: str, pos: int, where: str, in_default: bool) -> tuple[tuple[_Part, ...], int]:
    """Parse from ``pos`` to the end, or to the ``}`` closing a default."""
    parts: list[_Part] = []
    literal: list[str] = []
    while pos < len(text):
        if in_default and text[pos] == "}":
            break
        if text.startswith("$$", pos):
            literal.append("$")
            pos += 2
        elif text.startswith("${", pos):
            if literal:
                parts.append("".join(literal))
                literal.clear()
            ref, pos = _parse_ref(text, pos, where)
            parts.append(ref)
        else:
            literal.append(text[pos])
            pos += 1
    if literal:
        parts.append("".join(literal))
    return tuple(parts), pos


def _parse_ref(text: str, start: int, where: str) -> tuple[_Ref, int]:
    """Parse the ``${...}`` reference starting at ``start``."""
    match = _NAME.match(text, start + 2)
    if match is None:
        raise EnvResolveError(f"{where}: invalid variable name at offset {start + 2}")
    pos = match.end()
    default = None
    if text.startswith(":-", pos):
        default, pos = _parse_parts(text, pos + 2, where, in_default=True)
    if pos >= len(text):
        raise EnvResolveError(f"{where}: unterminated '${{' at offset {start}")
    if text[pos] != "}":
        raise EnvResolveError(f"{where}: unsupported syntax at offset {pos}")
    return _Ref(match.group(), default), pos + 1


class _Resolver:
    """Depth-first expansion with memoisation and cycle detection."""

    def __init__(self, templates: dict[str, tuple[_Part, ...]]) -> None:
        self._templates = templates
        self._values: dict[str, str] = {}
        self._failed: set[str] = set()
        self._stack: list[str] = []
        self._missing: set[MissingReference] = set()
        self._cycles: set[tuple[str, ...]] = set()

    def resolve(self, name: str) -> str | None:
        """Return the expanded value of a defined name, or None if it is unresolvable."""
        if name in self._values:
            return self._values[name]
        if name in self._failed:
            return None
        if name in self._stack:
            self._cycles.add(_canonical_cycle(self._stack[self._stack.index(name) :]))
            return None
        self._stack.append(name)
        value = self._expand(name, self._templates[name])
        self._stack.pop()
        if value is None:
            self._failed.add(name)
        else:
            self._values[name] = value
        return value

    def _expand(self, owner: str, parts: tuple[_Part, ...]) -> str | None:
        # Every part is expanded, even after a failure, so all diagnostics are collected.
        pieces: list[str] = []
        failed = False
        for part in parts:
            value = part if isinstance(part, str) else self._lookup(owner, part)
            if value is None:
                failed = True
            else:
                pieces.append(value)
        return None if failed else "".join(pieces)

    def _lookup(self, owner: str, ref: _Ref) -> str | None:
        if ref.name in self._templates:
            value = self.resolve(ref.name)
            if value != "" or ref.default is None:
                return value
        elif ref.default is None:
            self._missing.add(MissingReference(owner, ref.name))
            return None
        return self._expand(owner, ref.default)

    def result(self) -> ResolveResult:
        return ResolveResult(
            values={name: self._values[name] for name in sorted(self._values)},
            missing=tuple(sorted(self._missing)),
            cycles=tuple(sorted(self._cycles)),
            unresolved=tuple(sorted(self._failed)),
        )


def _canonical_cycle(cycle: list[str]) -> tuple[str, ...]:
    """Rotate ``cycle`` to start at its smallest name so each cycle has one spelling."""
    start = cycle.index(min(cycle))
    return tuple(cycle[start:] + cycle[:start])
