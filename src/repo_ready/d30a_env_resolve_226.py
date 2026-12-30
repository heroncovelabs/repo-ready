"""Resolve layered environment variable templates (variant d30a-226).

``resolve_layers`` merges a sequence of mappings (later layers override earlier
ones) and expands the templates found in every value:

- ``${NAME}`` is replaced by the resolved value of ``NAME``;
- ``${NAME:-default}`` uses ``default`` when ``NAME`` is undefined or resolves
  to the empty string (shell semantics).  The default is itself a template and
  is only evaluated when it is needed;
- ``$$`` is a literal ``$``.  Any other use of ``$`` is malformed.

Malformed input (non-mapping layers, invalid names, non-string values,
unterminated or invalid references, defaults or reference chains nested deeper
than ``MAX_DEPTH``) raises :class:`EnvResolveError`.  Messages
name the layer, key and offset but never echo values, which may be secret.

Unresolvable keys are reported, not raised: references to undefined names
without a default are collected as :class:`MissingReference` diagnostics and
reference cycles as tuples of names.  All output is sorted, so results are
deterministic regardless of mapping insertion order.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
MAX_DEPTH = 64

__all__ = [
    "MAX_DEPTH",
    "EnvResolveError",
    "MissingReference",
    "Resolution",
    "resolve_layers",
]


class EnvResolveError(ValueError):
    """Raised for malformed input or, via :meth:`Resolution.require`, unresolved keys."""


@dataclass(frozen=True)
class MissingReference:
    """An undefined name referenced without a default."""

    name: str
    referenced_by: tuple[str, ...]


@dataclass(frozen=True)
class Resolution:
    """Outcome of :func:`resolve_layers`.

    ``values`` holds every key that resolved fully, in key order.  ``unresolved``
    lists keys that could not be resolved because of a missing reference or a
    cycle (directly or through another key).
    """

    values: dict[str, str]
    unresolved: tuple[str, ...]
    missing: tuple[MissingReference, ...]
    cycles: tuple[tuple[str, ...], ...]

    @property
    def ok(self) -> bool:
        return not self.unresolved

    def require(self) -> dict[str, str]:
        """Return ``values`` or raise :class:`EnvResolveError` describing failures."""
        if self.ok:
            return dict(self.values)
        problems = [
            f"missing {ref.name} (referenced by {', '.join(ref.referenced_by)})"
            for ref in self.missing
        ]
        problems += [f"cycle {' -> '.join(cycle + cycle[:1])}" for cycle in self.cycles]
        raise EnvResolveError("unresolved environment: " + "; ".join(problems))


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[str | _Ref, ...] | None


_Template = tuple["str | _Ref", ...]


class _Parser:
    def __init__(self, text: str, where: str) -> None:
        self.text = text
        self.where = where
        self.pos = 0

    def fail(self, message: str) -> EnvResolveError:
        return EnvResolveError(f"{self.where}: {message} at offset {self.pos}")

    def parse(self, depth: int = 0, in_default: bool = False) -> _Template:
        if depth > MAX_DEPTH:
            raise self.fail(f"defaults nested deeper than {MAX_DEPTH} levels")
        parts: list[str | _Ref] = []
        literal: list[str] = []
        text = self.text
        while self.pos < len(text):
            char = text[self.pos]
            if char == "}" and in_default:
                break
            if char != "$":
                literal.append(char)
                self.pos += 1
                continue
            following = text[self.pos + 1 : self.pos + 2]
            if following == "$":
                literal.append("$")
                self.pos += 2
            elif following == "{":
                if literal:
                    parts.append("".join(literal))
                    literal = []
                parts.append(self.parse_ref(depth))
            else:
                raise self.fail("'$' must be followed by '{' or '$'")
        if literal:
            parts.append("".join(literal))
        return tuple(parts)

    def parse_ref(self, depth: int) -> _Ref:
        start = self.pos
        self.pos += 2
        text = self.text
        end = self.pos
        while end < len(text) and text[end].isascii() and (text[end].isalnum() or text[end] == "_"):
            end += 1
        if end >= len(text):
            self.pos = start
            raise self.fail("unterminated reference")
        name = text[self.pos : end]
        if not NAME_RE.fullmatch(name):
            raise self.fail("invalid variable name")
        self.pos = end
        if text.startswith(":-", self.pos):
            self.pos += 2
            default = self.parse(depth + 1, in_default=True)
            if self.pos >= len(text):
                self.pos = start
                raise self.fail("unterminated reference")
            self.pos += 1
            return _Ref(name, default)
        if text[self.pos] != "}":
            raise self.fail("expected '}' or ':-'")
        self.pos += 1
        return _Ref(name, None)


def _parse_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, _Template]:
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, _Template] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping")
        for key, value in layer.items():
            if not isinstance(key, str) or not NAME_RE.fullmatch(key):
                raise EnvResolveError(f"layer {index}: invalid variable name {key!r}")
            if not isinstance(value, str):
                raise EnvResolveError(f"layer {index} key {key}: value must be a string")
            if "\x00" in value:
                raise EnvResolveError(f"layer {index} key {key}: value contains NUL")
            merged[key] = _Parser(value, f"layer {index} key {key}").parse()
    return merged


class _Resolver:
    def __init__(self, templates: dict[str, _Template]) -> None:
        self.templates = templates
        self.resolved: dict[str, str] = {}
        self.failed: set[str] = set()
        self.stack: list[str] = []
        self.missing: dict[str, set[str]] = {}
        self.cycles: set[tuple[str, ...]] = set()

    def evaluate(self, name: str) -> str | None:
        if name in self.resolved:
            return self.resolved[name]
        if name in self.failed:
            return None
        if name in self.stack:
            cycle = self.stack[self.stack.index(name) :]
            pivot = cycle.index(min(cycle))
            self.cycles.add(tuple(cycle[pivot:] + cycle[:pivot]))
            return None
        if len(self.stack) >= MAX_DEPTH:
            raise EnvResolveError(f"reference chain deeper than {MAX_DEPTH} levels at {name}")
        self.stack.append(name)
        value = self.render(self.templates[name], name)
        self.stack.pop()
        if value is None:
            self.failed.add(name)
        else:
            self.resolved[name] = value
        return value

    def render(self, template: _Template, owner: str) -> str | None:
        out: list[str] = []
        ok = True
        for part in template:
            if isinstance(part, str):
                out.append(part)
                continue
            if part.name in self.templates:
                value = self.evaluate(part.name)
                if value is None:
                    ok = False
                    continue
                if value or part.default is None:
                    out.append(value)
                    continue
            elif part.default is None:
                self.missing.setdefault(part.name, set()).add(owner)
                ok = False
                continue
            value = self.render(part.default, owner)
            if value is None:
                ok = False
            else:
                out.append(value)
        return "".join(out) if ok else None


def resolve_layers(layers: Sequence[Mapping[str, str]]) -> Resolution:
    """Merge ``layers`` (later wins) and resolve every value's template."""
    templates = _parse_layers(layers)
    resolver = _Resolver(templates)
    for name in sorted(templates):
        resolver.evaluate(name)
    return Resolution(
        values={name: resolver.resolved[name] for name in sorted(resolver.resolved)},
        unresolved=tuple(sorted(resolver.failed)),
        missing=tuple(
            MissingReference(name, tuple(sorted(owners)))
            for name, owners in sorted(resolver.missing.items())
        ),
        cycles=tuple(sorted(resolver.cycles)),
    )
