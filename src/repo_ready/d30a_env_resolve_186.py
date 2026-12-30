"""Resolve layered environment variable templates (variant d30a-186).

``resolve_env`` merges a sequence of layers (later layers override earlier
ones) and expands references inside every value.  The template syntax is:

- ``${NAME}`` - the resolved value of ``NAME``;
- ``${NAME:-default}`` - the value of ``NAME``, or ``default`` when ``NAME``
  is undefined or resolves to the empty string.  ``default`` is itself a
  template and may contain further references;
- ``$$`` - a literal ``$``.

Any other use of ``$`` is malformed.  Names must match
``[A-Za-z_][A-Za-z0-9_]*``.  Malformed input raises ``EnvResolveError`` whose
message names the layer or key and offset, never the value itself.

Problems that only appear while resolving are reported, not raised:

- a reference to an undefined name without a default is a ``MissingReference``;
- keys that reference each other (including themselves) form a cycle;
- a key is unresolved when it has a missing reference, sits on a cycle, or
  references a defined key that is itself unresolved.

Every collection in the ``Resolution`` is sorted, so identical inputs always
produce an identical result.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NAME_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_")


class EnvResolveError(ValueError):
    """Raised when layers, keys or templates are malformed."""


@dataclass(frozen=True)
class MissingReference:
    """``key`` references ``name``, which no layer defines and has no default."""

    key: str
    name: str


@dataclass(frozen=True)
class Resolution:
    """Outcome of resolving all layers.

    ``values`` holds every successfully resolved key in sorted order;
    ``missing`` is sorted by ``(key, name)``; each cycle starts at its
    smallest key and the cycles are sorted; ``unresolved`` is sorted.
    """

    values: Mapping[str, str]
    missing: tuple[MissingReference, ...]
    cycles: tuple[tuple[str, ...], ...]
    unresolved: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.unresolved


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Part, ...] | None


_Part = str | _Ref


def resolve_env(layers: Sequence[Mapping[str, str]]) -> Resolution:
    """Merge ``layers`` (later wins) and expand every template value."""
    return _Resolver(_merge(layers)).run()


def _merge(layers: Sequence[Mapping[str, str]]) -> dict[str, tuple[_Part, ...]]:
    """Validate and parse every layer, including values later overridden."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, tuple[_Part, ...]] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping")
        for key, value in layer.items():
            if not isinstance(key, str) or not _NAME_RE.fullmatch(key):
                raise EnvResolveError(f"layer {index} has an invalid key {key!r}")
            if not isinstance(value, str):
                raise EnvResolveError(f"layer {index} key {key} must have a string value")
            if "\x00" in value:
                raise EnvResolveError(f"layer {index} key {key} value contains a NUL byte")
            merged[key] = _parse_parts(key, value, 0, nested=False)[0]
    return merged


def _parse_parts(key: str, text: str, pos: int, *, nested: bool) -> tuple[tuple[_Part, ...], int]:
    """Parse from ``pos`` up to the end of text, or up to ``}`` when nested."""
    parts: list[_Part] = []
    literal: list[str] = []
    while pos < len(text):
        char = text[pos]
        if char == "}" and nested:
            break
        if char != "$":
            literal.append(char)
            pos += 1
            continue
        following = text[pos + 1 : pos + 2]
        if following == "$":
            literal.append("$")
            pos += 2
        elif following == "{":
            if literal:
                parts.append("".join(literal))
                literal.clear()
            ref, pos = _parse_ref(key, text, pos)
            parts.append(ref)
        else:
            raise EnvResolveError(f"key {key}: lone '$' at offset {pos}")
    else:
        if nested:
            raise EnvResolveError(f"key {key}: unterminated default")
    if literal:
        parts.append("".join(literal))
    return tuple(parts), pos


def _parse_ref(key: str, text: str, start: int) -> tuple[_Ref, int]:
    """Parse ``${...}`` starting at the ``$`` at ``start``; return the end offset."""
    name_start = start + 2
    pos = name_start
    while pos < len(text) and text[pos] in _NAME_CHARS:
        pos += 1
    name = text[name_start:pos]
    if pos >= len(text):
        raise EnvResolveError(f"key {key}: unterminated reference at offset {start}")
    if not _NAME_RE.fullmatch(name):
        raise EnvResolveError(f"key {key}: invalid variable name at offset {start}")
    if text[pos] == "}":
        return _Ref(name, None), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse_parts(key, text, pos + 2, nested=True)
        return _Ref(name, default), pos + 1
    raise EnvResolveError(f"key {key}: expected '}}' or ':-' at offset {pos}")


class _Resolver:
    def __init__(self, templates: dict[str, tuple[_Part, ...]]) -> None:
        self._templates = templates
        self._values: dict[str, str] = {}
        self._failed: set[str] = set()
        self._stack: list[str] = []
        self._missing: set[MissingReference] = set()
        self._cycles: set[tuple[str, ...]] = set()

    def run(self) -> Resolution:
        for key in sorted(self._templates):
            self._resolve(key)
        return Resolution(
            values=MappingProxyType(dict(sorted(self._values.items()))),
            missing=tuple(sorted(self._missing, key=lambda m: (m.key, m.name))),
            cycles=tuple(sorted(self._cycles)),
            unresolved=tuple(sorted(self._failed)),
        )

    def _resolve(self, key: str) -> str | None:
        if key in self._values:
            return self._values[key]
        if key in self._failed:
            return None
        if key in self._stack:
            self._record_cycle(self._stack[self._stack.index(key) :])
            return None
        self._stack.append(key)
        value = self._expand(key, self._templates[key])
        self._stack.pop()
        if value is None:
            self._failed.add(key)
        else:
            self._values[key] = value
        return value

    def _expand(self, key: str, parts: tuple[_Part, ...]) -> str | None:
        """Expand every part, collecting all diagnostics before failing."""
        pieces: list[str] = []
        ok = True
        for part in parts:
            value = part if isinstance(part, str) else self._lookup(key, part)
            if value is None:
                ok = False
            else:
                pieces.append(value)
        return "".join(pieces) if ok else None

    def _lookup(self, key: str, ref: _Ref) -> str | None:
        if ref.name in self._templates:
            value = self._resolve(ref.name)
            if value == "" and ref.default is not None:
                return self._expand(key, ref.default)
            return value
        if ref.default is not None:
            return self._expand(key, ref.default)
        self._missing.add(MissingReference(key, ref.name))
        return None

    def _record_cycle(self, members: list[str]) -> None:
        first = members.index(min(members))
        self._cycles.add(tuple(members[first:] + members[:first]))
