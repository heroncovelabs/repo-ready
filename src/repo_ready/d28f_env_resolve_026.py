"""Resolve layered environment variable templates (variant d28f-026).

``resolve_env`` merges a sequence of layers (mappings of variable name to
template string, later layers overriding earlier ones) and expands every
template against the merged result.  The template syntax is:

- ``${NAME}`` substitutes the resolved value of ``NAME``;
- ``${NAME:-default}`` substitutes ``default`` when ``NAME`` is unset or
  resolves to the empty string.  ``default`` is itself a template, so
  ``${A:-${B}}`` is allowed, and it is only expanded when it is used;
- ``$$`` is a literal ``$``; any other ``$`` not followed by ``{`` is literal.

Defaults are lazy, so references inside an unused default are never followed.
A reference to an unset variable without a default is reported as a
:class:`MissingReference`; the variable holding it, and everything depending on
it, is left out of the resolved values.  Reference cycles raise
:class:`EnvCycleError`.  Keys are processed in sorted order so diagnostics and
results are deterministic regardless of input ordering.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DEFAULT_OP = ":-"


class EnvResolveError(ValueError):
    """Base class for every error raised by this module."""


class TemplateSyntaxError(EnvResolveError):
    """A template string is malformed."""

    def __init__(self, key: str, position: int, reason: str) -> None:
        super().__init__(f"{key}: {reason} at position {position}")
        self.key = key
        self.position = position
        self.reason = reason


class EnvCycleError(EnvResolveError):
    """Templates reference each other in a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("reference cycle: " + " -> ".join(cycle))
        self.cycle = cycle


class MissingKeyError(EnvResolveError):
    """Raised by :meth:`EnvResolution.require` when references are missing."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        details = ", ".join(f"{m.key} (referenced by {m.referenced_by})" for m in missing)
        super().__init__(f"missing variables: {details}")
        self.missing = missing


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` placeholder in a template."""

    name: str
    default: tuple[Part, ...] | None = None


Part = str | Reference


@dataclass(frozen=True, order=True)
class MissingReference:
    """``referenced_by`` refers to the unset variable ``key`` with no default."""

    key: str
    referenced_by: str


@dataclass(frozen=True)
class EnvResolution:
    """Result of :func:`resolve_env`.

    ``values`` holds every fully resolved variable in sorted key order.
    ``unresolved`` lists, sorted, the variables left out because they depend
    (directly or transitively) on a missing reference, and ``missing`` lists
    each such missing reference once, sorted by ``(key, referenced_by)``.
    """

    values: dict[str, str]
    unresolved: tuple[str, ...] = ()
    missing: tuple[MissingReference, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.missing

    def require(self) -> dict[str, str]:
        """Return ``values``, raising :class:`MissingKeyError` if anything is missing."""
        if self.missing:
            raise MissingKeyError(self.missing)
        return self.values


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Validate ``layers`` and merge them, later layers winning, keys sorted."""
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layer {index}: key {key!r} must be a string")
            if not _NAME_RE.fullmatch(key):
                raise EnvResolveError(f"layer {index}: invalid variable name {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"layer {index}: value of {key} must be a string")
            merged[key] = value
    return dict(sorted(merged.items()))


def parse_template(template: str, key: str = "<template>") -> tuple[Part, ...]:
    """Parse ``template`` into literal strings and :class:`Reference` parts.

    ``key`` only labels :class:`TemplateSyntaxError` messages.
    """
    if not isinstance(template, str):
        raise TypeError("template must be a string")
    parts, _ = _parse_parts(template, 0, key, nested=False)
    return parts


def _parse_parts(text: str, pos: int, key: str, nested: bool) -> tuple[tuple[Part, ...], int]:
    """Parse from ``pos`` to the end, or to the closing ``}`` when ``nested``."""
    parts: list[Part] = []
    literal: list[str] = []
    while pos < len(text):
        char = text[pos]
        if nested and char == "}":
            break
        if text.startswith("$$", pos):
            literal.append("$")
            pos += 2
        elif text.startswith("${", pos):
            if literal:
                parts.append("".join(literal))
                literal = []
            reference, pos = _parse_reference(text, pos, key)
            parts.append(reference)
        else:
            literal.append(char)
            pos += 1
    else:
        if nested:
            raise TemplateSyntaxError(key, len(text), "unterminated '${'")
    if literal:
        parts.append("".join(literal))
    return tuple(parts), pos


def _parse_reference(text: str, start: int, key: str) -> tuple[Reference, int]:
    """Parse the placeholder opening at ``start``; return it and the index after ``}``."""
    match = _NAME_RE.match(text, start + 2)
    if match is None:
        raise TemplateSyntaxError(key, start + 2, "expected variable name after '${'")
    name, pos = match.group(), match.end()
    if text.startswith("}", pos):
        return Reference(name), pos + 1
    if text.startswith(_DEFAULT_OP, pos):
        default, pos = _parse_parts(text, pos + len(_DEFAULT_OP), key, nested=True)
        return Reference(name, default), pos + 1
    if pos == len(text):
        raise TemplateSyntaxError(key, pos, "unterminated '${'")
    raise TemplateSyntaxError(key, pos, f"unexpected {text[pos]!r} in reference to {name}")


class _Resolver:
    def __init__(self, templates: dict[str, tuple[Part, ...]]) -> None:
        self.templates = templates
        self.results: dict[str, str | None] = {}
        self.stack: list[str] = []
        self.missing: set[MissingReference] = set()

    def resolve(self, name: str) -> str | None:
        """Return the value of the defined variable ``name``, or ``None`` if unresolved."""
        if name in self.results:
            return self.results[name]
        if name in self.stack:
            raise EnvCycleError(tuple(self.stack[self.stack.index(name) :]) + (name,))
        self.stack.append(name)
        value = self.expand(self.templates[name], owner=name)
        self.stack.pop()
        self.results[name] = value
        return value

    def expand(self, parts: tuple[Part, ...], owner: str) -> str | None:
        # Keep expanding after a failure so every missing reference is reported.
        pieces: list[str] = []
        complete = True
        for part in parts:
            value = part if isinstance(part, str) else self.substitute(part, owner)
            if value is None:
                complete = False
            else:
                pieces.append(value)
        return "".join(pieces) if complete else None

    def substitute(self, reference: Reference, owner: str) -> str | None:
        defined = reference.name in self.templates
        value = self.resolve(reference.name) if defined else None
        if reference.default is not None and (not defined or value == ""):
            return self.expand(reference.default, owner)
        if not defined:
            self.missing.add(MissingReference(reference.name, owner))
        return value


def resolve_env(layers: Sequence[Mapping[str, str]]) -> EnvResolution:
    """Merge ``layers`` (later wins) and expand every template.

    Raises :class:`TypeError` or :class:`EnvResolveError` for malformed layers,
    :class:`TemplateSyntaxError` for malformed templates and
    :class:`EnvCycleError` for reference cycles.
    """
    merged = merge_layers(layers)
    templates = {key: parse_template(value, key) for key, value in merged.items()}
    resolver = _Resolver(templates)
    for key in templates:
        resolver.resolve(key)
    values = {key: value for key, value in resolver.results.items() if value is not None}
    return EnvResolution(
        values=dict(sorted(values.items())),
        unresolved=tuple(sorted(k for k, v in resolver.results.items() if v is None)),
        missing=tuple(sorted(resolver.missing)),
    )
