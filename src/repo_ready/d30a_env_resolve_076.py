"""Resolve layered environment variable templates.

Templates use two forms of reference::

    ${NAME}              value of NAME; missing NAME is an error
    ${NAME:-default}     value of NAME, or ``default`` when NAME is unset or ``""``

A default may itself contain references, and a variable's value may be a
template too, so values are expanded recursively.  Text outside references is
literal; a ``$`` not followed by ``{`` is literal as well.

Layers are mappings searched in order: the first layer that defines a name
wins.  Every layer is validated in full before any lookup, so malformed records
are rejected even when they would not change the result.

The module is pure standard library and never reads ``os.environ``.

Errors (all subclasses of :class:`EnvResolveError`, itself a ``ValueError``):

- :class:`MalformedTemplateError` - bad syntax, invalid name, or too deep nesting;
- :class:`MissingVariableError` - names without a value or default, sorted;
- :class:`CyclicReferenceError` - a variable that (indirectly) refers to itself;
- ``TypeError`` for wrong argument types (wrong types are never coerced).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "CyclicReferenceError",
    "EnvResolveError",
    "Literal",
    "MalformedTemplateError",
    "MissingVariableError",
    "Reference",
    "Segment",
    "parse_template",
    "resolve_env_template",
]

MAX_NESTING = 32
"""Maximum nesting of ``${...:-...}`` defaults inside each other."""

MAX_EXPANSION_DEPTH = 64
"""Maximum chain of variables expanded through one another."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for template resolution failures."""


class MalformedTemplateError(EnvResolveError):
    """Raised for syntax errors, invalid variable names or excessive nesting."""


class MissingVariableError(EnvResolveError):
    """Raised when variables have neither a value nor a default.

    ``names`` holds the sorted, de-duplicated missing variable names.
    """

    def __init__(self, names: tuple[str, ...]) -> None:
        self.names = names
        super().__init__("missing environment variables without default: " + ", ".join(names))


class CyclicReferenceError(EnvResolveError):
    """Raised when a variable refers to itself, directly or indirectly.

    ``cycle`` lists the names along the loop, starting and ending with the
    repeated name, e.g. ``("A", "B", "A")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cyclic environment reference: " + " -> ".join(cycle))


@dataclass(frozen=True)
class Literal:
    """Plain text outside any reference."""

    text: str


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when the reference has no ``:-`` part, and otherwise
    a tuple of segments (possibly empty for ``${name:-}``).
    """

    name: str
    default: tuple[Segment, ...] | None


Segment = Union[Literal, Reference]


def parse_template(template: str) -> tuple[Segment, ...]:
    """Parse ``template`` into literal and reference segments, in order.

    Raises :class:`TypeError` if ``template`` is not a ``str`` and
    :class:`MalformedTemplateError` on syntax errors.
    """
    _check_str(template, "template")
    segments, pos = _parse(template, 0, nested=False, depth=0)
    if pos != len(template):  # pragma: no cover - top-level parse consumes all input
        raise MalformedTemplateError(f"unexpected text at offset {pos}")
    return segments


def resolve_env_template(template: str, layers: Sequence[Mapping[str, str]]) -> str:
    """Expand ``template`` using ``layers`` (earlier layers take precedence).

    ``layers`` must be a sequence (not a ``str`` or mapping) of mappings whose
    keys are variable names and whose values are ``str``.  An empty sequence is
    valid and makes every reference unresolved.

    Raises :class:`TypeError` for wrong argument types, :class:`MalformedTemplateError`
    for bad syntax, :class:`CyclicReferenceError` for cycles and
    :class:`MissingVariableError` (listing every missing name) for unresolved
    references without a default.
    """
    _check_str(template, "template")
    tables = _validate_layers(layers)
    renderer = _Renderer(tables)
    result = renderer.render(parse_template(template), ())
    if renderer.missing:
        raise MissingVariableError(tuple(sorted(renderer.missing)))
    return result


def _check_str(value: object, label: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be str, not {type(value).__name__}")


def _validate_layers(layers: object) -> tuple[dict[str, str], ...]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, not {type(layers).__name__}")
    tables: list[dict[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layers[{index}] must be a mapping, not {type(layer).__name__}")
        table: dict[str, str] = {}
        for key, value in layer.items():
            if not isinstance(key, str) or _NAME_RE.fullmatch(key) is None:
                raise TypeError(f"layers[{index}] has an invalid variable name: {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"layers[{index}][{key!r}] must be str, not {type(value).__name__}")
            table[key] = value
        tables.append(table)
    return tuple(tables)


def _parse(text: str, pos: int, nested: bool, depth: int) -> tuple[tuple[Segment, ...], int]:
    """Parse segments from ``pos``; inside a default, stop before an unmatched ``}``."""
    if depth > MAX_NESTING:
        raise MalformedTemplateError(f"defaults nested deeper than {MAX_NESTING} levels")
    segments: list[Segment] = []
    buffer: list[str] = []
    while pos < len(text):
        if nested and text[pos] == "}":
            break
        if text.startswith("${", pos):
            if buffer:
                segments.append(Literal("".join(buffer)))
                buffer = []
            reference, pos = _parse_reference(text, pos + 2, depth)
            segments.append(reference)
            continue
        buffer.append(text[pos])
        pos += 1
    if buffer:
        segments.append(Literal("".join(buffer)))
    return tuple(segments), pos


def _parse_reference(text: str, pos: int, depth: int) -> tuple[Reference, int]:
    """Parse the body of ``${...}`` starting just after ``${``."""
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise MalformedTemplateError(f"invalid or missing variable name at offset {pos}")
    name = match.group()
    pos = match.end()
    if pos >= len(text):
        raise MalformedTemplateError(f"unterminated reference to {name!r}")
    if text[pos] == "}":
        return Reference(name, None), pos + 1
    if not text.startswith(":-", pos):
        raise MalformedTemplateError(f"expected '}}' or ':-' after {name!r} at offset {pos}")
    default, pos = _parse(text, pos + 2, nested=True, depth=depth + 1)
    if pos >= len(text) or text[pos] != "}":
        raise MalformedTemplateError(f"unterminated default for {name!r}")
    return Reference(name, default), pos + 1


class _Renderer:
    """Expands segments against validated layers, collecting missing names."""

    def __init__(self, tables: tuple[dict[str, str], ...]) -> None:
        self._tables = tables
        self.missing: set[str] = set()

    def render(self, segments: tuple[Segment, ...], stack: tuple[str, ...]) -> str:
        parts: list[str] = []
        for segment in segments:
            if isinstance(segment, Literal):
                parts.append(segment.text)
            else:
                parts.append(self._reference(segment, stack))
        return "".join(parts)

    def _lookup(self, name: str) -> str | None:
        for table in self._tables:
            if name in table:
                return table[name]
        return None

    def _reference(self, reference: Reference, stack: tuple[str, ...]) -> str:
        name = reference.name
        if name in stack:
            index = stack.index(name)
            raise CyclicReferenceError(stack[index:] + (name,))
        if len(stack) >= MAX_EXPANSION_DEPTH:
            raise EnvResolveError(f"variable expansion deeper than {MAX_EXPANSION_DEPTH} levels at {name!r}")
        inner = stack + (name,)
        value = self._lookup(name)
        if value is None or (value == "" and reference.default is not None):
            if reference.default is not None:
                return self.render(reference.default, inner)
            self.missing.add(name)
            return ""
        try:
            segments, _ = _parse(value, 0, nested=False, depth=0)
        except MalformedTemplateError as exc:
            raise MalformedTemplateError(f"value of {name!r}: {exc}") from None
        return self.render(segments, inner)
