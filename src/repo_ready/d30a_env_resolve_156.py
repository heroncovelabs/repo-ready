"""Resolve layered environment variable templates (variant d30a-156).

:func:`resolve` merges a sequence of layers (mappings of variable name to raw
template) where later layers override earlier ones, then expands every value.

Template syntax inside values:

* ``${NAME}`` is replaced by the resolved value of ``NAME``.
* ``${NAME:-default}`` uses ``default`` when ``NAME`` is undefined or resolves
  to the empty string (shell semantics).  The default is itself a template and
  may contain references; it is only expanded when it is used.
* ``$$`` is a literal ``$``.  Any other ``$`` is a syntax error, as is an
  unterminated ``${``.  A default cannot contain a literal ``}``.

Names must match ``[A-Za-z_][A-Za-z0-9_]*``.  Malformed templates raise
:class:`TemplateSyntaxError`, reference cycles raise :class:`CycleError`, and
references to undefined variables without a default are collected across the
whole environment and raised together as :class:`MissingVariableError`.
Results and diagnostics are always ordered by variable name.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

DEFAULT_MAX_DEPTH = 64

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NAME_CHARS = re.compile(r"[A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for invalid layers, options or unresolvable environments."""


class TemplateSyntaxError(EnvResolveError):
    """Raised when a variable's template is malformed."""

    def __init__(self, key: str, offset: int, reason: str) -> None:
        self.key = key
        self.offset = offset
        self.reason = reason
        super().__init__(f"{key}: {reason} at offset {offset}")


class CycleError(EnvResolveError):
    """Raised when variables reference each other in a loop."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("reference cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class MissingReference:
    """A reference to ``name`` from the template of ``key`` that has no value."""

    key: str
    name: str


class MissingVariableError(EnvResolveError):
    """Raised when references to undefined variables have no default."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        self.missing = missing
        details = ", ".join(f"${{{ref.name}}} (referenced by {ref.key})" for ref in missing)
        super().__init__(f"{len(missing)} unresolved reference(s): {details}")


@dataclass(frozen=True)
class ResolvedVariable:
    """A fully expanded variable and the index of the layer that defined it."""

    name: str
    value: str
    layer: int


@dataclass(frozen=True)
class Resolution:
    """The expanded environment, ordered by variable name."""

    variables: tuple[ResolvedVariable, ...]

    def as_dict(self) -> dict[str, str]:
        return {variable.name: variable.value for variable in self.variables}


@dataclass(frozen=True)
class _Reference:
    name: str
    default: tuple[_Part, ...] | None


_Part = str | _Reference


def _parse(key: str, text: str, pos: int, nested: bool) -> tuple[tuple[_Part, ...], int]:
    """Parse ``text`` from ``pos``; a nested parse stops after its closing ``}``."""
    parts: list[_Part] = []
    literal: list[str] = []

    def flush() -> None:
        if literal:
            parts.append("".join(literal))
            literal.clear()

    i = pos
    while i < len(text):
        char = text[i]
        if char == "}" and nested:
            flush()
            return tuple(parts), i + 1
        if char != "$":
            literal.append(char)
            i += 1
            continue
        following = text[i + 1 : i + 2]
        if following == "$":
            literal.append("$")
            i += 2
            continue
        if following != "{":
            raise TemplateSyntaxError(key, i, "'$' must be followed by '{' or '$'")
        flush()
        start = i + 2
        end = _NAME_CHARS.match(text, start).end()
        name = text[start:end]
        if end >= len(text):
            raise TemplateSyntaxError(key, i, "unterminated '${'")
        if not _NAME.fullmatch(name):
            raise TemplateSyntaxError(key, start, f"invalid variable name {name!r}")
        if text[end] == "}":
            parts.append(_Reference(name, None))
            i = end + 1
        elif text.startswith(":-", end):
            default, i = _parse(key, text, end + 2, nested=True)
            parts.append(_Reference(name, default))
        else:
            raise TemplateSyntaxError(key, end, f"unexpected {text[end]!r} after variable name")
    if nested:
        raise TemplateSyntaxError(key, len(text), "unterminated default, missing '}'")
    flush()
    return tuple(parts), i


class _Resolver:
    def __init__(self, raw: Mapping[str, str], max_depth: int) -> None:
        self._templates = {key: _parse(key, raw[key], 0, nested=False)[0] for key in sorted(raw)}
        self._max_depth = max_depth
        self._resolved: dict[str, str] = {}
        self._stack: list[str] = []
        self.missing: set[MissingReference] = set()

    def value_of(self, name: str) -> str:
        if name in self._resolved:
            return self._resolved[name]
        if name in self._stack:
            raise CycleError((*self._stack[self._stack.index(name) :], name))
        if len(self._stack) >= self._max_depth:
            raise EnvResolveError(f"reference chain deeper than max_depth={self._max_depth} at {name}")
        self._stack.append(name)
        value = self._render(self._templates[name], name)
        self._stack.pop()
        self._resolved[name] = value
        return value

    def _render(self, parts: tuple[_Part, ...], key: str) -> str:
        out: list[str] = []
        for part in parts:
            if isinstance(part, str):
                out.append(part)
                continue
            if part.name in self._templates:
                value = self.value_of(part.name)
                if value or part.default is None:
                    out.append(value)
                    continue
            elif part.default is None:
                self.missing.add(MissingReference(key, part.name))
                continue
            out.append(self._render(part.default, key))
        return "".join(out)


def _validate_layer(index: int, layer: object) -> Mapping[str, str]:
    if not isinstance(layer, Mapping):
        raise EnvResolveError(f"layer {index} must be a mapping, got {type(layer).__name__}")
    for name, value in layer.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise EnvResolveError(f"layer {index}: invalid variable name {name!r}")
        if not isinstance(value, str):
            raise EnvResolveError(f"layer {index}: value of {name} must be a string, got {type(value).__name__}")
        if "\0" in value:
            raise EnvResolveError(f"layer {index}: value of {name} contains a NUL character")
    return layer


def resolve(layers: Sequence[Mapping[str, str]], *, max_depth: int = DEFAULT_MAX_DEPTH) -> Resolution:
    """Merge ``layers`` (later wins) and expand every template.

    ``max_depth`` bounds the length of a reference chain.  Raises
    :class:`EnvResolveError` (or one of its subclasses) for invalid input,
    syntax errors, cycles and missing references.
    """
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        raise EnvResolveError(f"max_depth must be a positive integer, got {max_depth!r}")

    raw: dict[str, str] = {}
    sources: dict[str, int] = {}
    for index, layer in enumerate(layers):
        for name, value in _validate_layer(index, layer).items():
            raw[name] = value
            sources[name] = index

    resolver = _Resolver(raw, max_depth)
    values = {name: resolver.value_of(name) for name in sorted(raw)}
    if resolver.missing:
        raise MissingVariableError(tuple(sorted(resolver.missing, key=lambda ref: (ref.key, ref.name))))
    return Resolution(tuple(ResolvedVariable(name, values[name], sources[name]) for name in sorted(raw)))
