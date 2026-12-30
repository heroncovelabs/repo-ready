"""Resolve layered environment variable templates (variant d30b-186).

``resolve_env`` merges a sequence of layers (mappings of variable name to
template string); a later layer overrides an earlier one.  Every merged
template is then expanded using this syntax:

- ``${NAME}`` is replaced by the resolved value of ``NAME``;
- ``${NAME:-default}`` uses ``default`` when ``NAME`` is undefined or resolves
  to the empty string, as in POSIX shells.  The default is itself a template
  and is only expanded when it is used;
- ``$$`` is a literal ``$``.  Any other ``$`` is a syntax error.

Variable names must fully match ``[A-Za-z_][A-Za-z0-9_]*``.  Malformed layers,
names and templates raise ``EnvInputError``/``TemplateSyntaxError``; a
reference cycle raises ``CycleError``; references to undefined variables
without a default are collected and raised together as
``MissingVariableError``.  Defaults nested, or references chained, more than
``MAX_NESTING`` levels deep raise ``TemplateSyntaxError``/``EnvInputError``
respectively.  Variables are processed in sorted name order, so
the same input always yields the same result or the same error.  Error
messages name variables and offsets, never template values.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

MAX_NESTING = 200


class EnvResolveError(ValueError):
    """Base class for every error raised by this module."""


class EnvInputError(EnvResolveError):
    """Raised when the layers, a variable name or a value has the wrong shape."""


class TemplateSyntaxError(EnvResolveError):
    """Raised when a template is not well formed."""

    def __init__(self, variable: str, offset: int, reason: str) -> None:
        super().__init__(f"{variable}: {reason} at offset {offset}")
        self.variable = variable
        self.offset = offset


class CycleError(EnvResolveError):
    """Raised when variables reference each other in a loop."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("reference cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True, order=True)
class MissingReference:
    """``variable``'s template references the undefined ``reference``."""

    variable: str
    reference: str


class MissingVariableError(EnvResolveError):
    """Raised when references to undefined variables have no default."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        details = ", ".join(f"{m.variable} -> {m.reference}" for m in missing)
        super().__init__(f"undefined references: {details}")
        self.missing = missing


@dataclass(frozen=True)
class ResolvedVariable:
    """A fully expanded variable and the index of the layer that defined it."""

    name: str
    value: str
    layer: int


@dataclass(frozen=True)
class ResolvedEnv:
    """All resolved variables, sorted by name."""

    variables: tuple[ResolvedVariable, ...]

    def as_dict(self) -> dict[str, str]:
        return {var.name: var.value for var in self.variables}


@dataclass(frozen=True)
class _Reference:
    name: str
    default: tuple[_Part, ...] | None


_Part = str | _Reference


def resolve_env(layers: Sequence[Mapping[str, str]]) -> ResolvedEnv:
    """Merge ``layers`` (later wins) and expand every template."""
    merged = _merge_layers(layers)
    parsed = {name: _parse_template(name, merged[name][0]) for name in sorted(merged)}
    resolver = _Resolver(parsed)
    values = {name: resolver.resolve(name) for name in parsed}
    if resolver.missing:
        raise MissingVariableError(tuple(sorted(resolver.missing)))
    return ResolvedEnv(
        tuple(ResolvedVariable(name, values[name], merged[name][1]) for name in parsed)
    )


def _merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, tuple[str, int]]:
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvInputError("layers must be a sequence of mappings")
    merged: dict[str, tuple[str, int]] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvInputError(f"layer {index} must be a mapping")
        for name, template in layer.items():
            if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
                raise EnvInputError(f"layer {index} has an invalid variable name: {name!r}")
            if not isinstance(template, str):
                raise EnvInputError(f"layer {index}: value of {name} must be a string")
            merged[name] = (template, index)
    return merged


def _parse_template(variable: str, template: str) -> tuple[_Part, ...]:
    return _parse_parts(variable, template, 0, depth=0)[0]


def _parse_parts(
    variable: str, template: str, pos: int, *, depth: int
) -> tuple[tuple[_Part, ...], int]:
    """Parse from ``pos`` until the end, or until a closing ``}`` if ``depth > 0``."""
    parts: list[_Part] = []
    text: list[str] = []
    while pos < len(template):
        char = template[pos]
        if char == "}" and depth > 0:
            break
        if char != "$":
            text.append(char)
            pos += 1
            continue
        following = template[pos + 1 : pos + 2]
        if following == "$":
            text.append("$")
            pos += 2
            continue
        if following != "{":
            raise TemplateSyntaxError(variable, pos, "'$' must be followed by '{' or '$'")
        if text:
            parts.append("".join(text))
            text = []
        reference, pos = _parse_reference(variable, template, pos, depth)
        parts.append(reference)
    if text:
        parts.append("".join(text))
    return tuple(parts), pos


def _parse_reference(
    variable: str, template: str, start: int, depth: int
) -> tuple[_Reference, int]:
    """Parse ``${NAME}`` or ``${NAME:-default}`` beginning at ``start``."""
    match = _NAME_RE.match(template, start + 2)
    if match is None:
        raise TemplateSyntaxError(variable, start, "invalid variable name in reference")
    pos = match.end()
    default: tuple[_Part, ...] | None = None
    if template.startswith(":-", pos):
        # The variable's own template is one level, each default adds one.
        if depth + 2 > MAX_NESTING:
            raise TemplateSyntaxError(variable, start, "defaults nested too deeply")
        default, pos = _parse_parts(variable, template, pos + 2, depth=depth + 1)
        if pos >= len(template):
            raise TemplateSyntaxError(variable, start, "unterminated reference")
    elif pos >= len(template):
        raise TemplateSyntaxError(variable, start, "unterminated reference")
    elif template[pos] != "}":
        raise TemplateSyntaxError(variable, start, "expected '}' or ':-' after variable name")
    return _Reference(match.group(), default), pos + 1


class _Resolver:
    def __init__(self, parsed: dict[str, tuple[_Part, ...]]) -> None:
        self._parsed = parsed
        self._values: dict[str, str] = {}
        self._stack: list[str] = []
        self._depth = 0
        self.missing: set[MissingReference] = set()

    def resolve(self, name: str) -> str:
        if name in self._values:
            return self._values[name]
        if name in self._stack:
            cycle = self._stack[self._stack.index(name) :] + [name]
            raise CycleError(tuple(cycle))
        self._stack.append(name)
        value = self._render(name, self._parsed[name])
        self._stack.pop()
        self._values[name] = value
        return value

    def _render(self, owner: str, parts: tuple[_Part, ...]) -> str:
        if self._depth >= MAX_NESTING:
            raise EnvInputError(f"{owner}: references nested more than {MAX_NESTING} levels deep")
        self._depth += 1
        pieces: list[str] = []
        for part in parts:
            if isinstance(part, str):
                pieces.append(part)
                continue
            value = self.resolve(part.name) if part.name in self._parsed else ""
            if value == "" and part.default is not None:
                value = self._render(owner, part.default)
            elif part.name not in self._parsed and part.default is None:
                self.missing.add(MissingReference(owner, part.name))
            pieces.append(value)
        self._depth -= 1
        return "".join(pieces)
