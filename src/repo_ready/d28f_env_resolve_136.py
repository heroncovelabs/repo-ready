"""Resolve layered environment variable templates such as ``${VAR:-default}``.

Pure standard library.  A *layer* is a mapping of variable names to template
strings.  Layers are ordered from highest to lowest priority: the first layer
defining a name supplies its template.

Template syntax
---------------
- ``${NAME}`` expands to the resolved value of ``NAME``.
- ``${NAME:-DEFAULT}`` uses ``DEFAULT`` when ``NAME`` is undefined or resolves
  to the empty string (shell semantics).  ``DEFAULT`` may itself contain
  references.
- ``$$`` yields a literal ``$``.  Any other ``$`` is literal text.
- Names must match ``[A-Za-z_][A-Za-z0-9_]*``.

Errors
------
- :class:`EnvTemplateError` for malformed templates (unterminated ``${``,
  bad names, non-string inputs, invalid layer keys).
- :class:`EnvCycleError` when a variable (transitively) references itself.

Missing references
------------------
A reference to a name that is undefined and has no default does not raise.
It expands to the empty string and is reported as a :class:`MissingReference`
naming the variable whose template contains it.  Results list these sorted.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "EnvCycleError",
    "EnvTemplateError",
    "MissingReference",
    "ResolvedEnv",
    "ExpandResult",
    "expand_template",
    "resolve_env",
]

MAX_DEPTH = 64

_NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
_NAME_RE = re.compile(_NAME_PATTERN)
_REF_BODY_RE = re.compile(rf"({_NAME_PATTERN})(?::-(.*))?", re.DOTALL)


class EnvTemplateError(ValueError):
    """Raised for malformed templates, names or layers."""


class EnvCycleError(EnvTemplateError):
    """Raised when variables reference each other in a cycle.

    ``path`` lists the cycle, e.g. ``("A", "B", "A")``.
    """

    def __init__(self, path: tuple[str, ...]) -> None:
        self.path = path
        super().__init__("cyclic reference: " + " -> ".join(path))


@dataclass(frozen=True)
class MissingReference:
    """A reference to an undefined variable without a default."""

    variable: str
    reference: str


@dataclass(frozen=True)
class ResolvedEnv:
    """Result of :func:`resolve_env`: resolved values sorted by name."""

    values: dict[str, str]
    missing: tuple[MissingReference, ...]


@dataclass(frozen=True)
class ExpandResult:
    """Result of :func:`expand_template`."""

    text: str
    missing: tuple[str, ...]


@dataclass(frozen=True)
class _Literal:
    text: str


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[object, ...] | None


def _parse(template: str, depth: int = 0) -> tuple[object, ...]:
    if depth > MAX_DEPTH:
        raise EnvTemplateError("template nesting exceeds maximum depth")
    segments: list[object] = []
    buffer: list[str] = []
    i = 0
    while i < len(template):
        char = template[i]
        if char != "$":
            buffer.append(char)
            i += 1
            continue
        nxt = template[i + 1 : i + 2]
        if nxt == "$":
            buffer.append("$")
            i += 2
        elif nxt == "{":
            end = _matching_brace(template, i + 2)
            body = template[i + 2 : end]
            match = _REF_BODY_RE.fullmatch(body)
            if match is None:
                raise EnvTemplateError(f"malformed reference: ${{{body}}}")
            if buffer:
                segments.append(_Literal("".join(buffer)))
                buffer = []
            default = None if match.group(2) is None else _parse(match.group(2), depth + 1)
            segments.append(_Ref(match.group(1), default))
            i = end + 1
        else:
            buffer.append("$")
            i += 1
    if buffer:
        segments.append(_Literal("".join(buffer)))
    return tuple(segments)


def _matching_brace(template: str, start: int) -> int:
    depth = 1
    for index in range(start, len(template)):
        if template[index] == "{":
            depth += 1
        elif template[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    raise EnvTemplateError(f"unterminated reference at position {start - 2}")


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string, got {type(value).__name__}")
    return value


def _normalise_layers(layers: object) -> list[Mapping[str, str]]:
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    result: list[Mapping[str, str]] = []
    for layer in layers:
        if not isinstance(layer, Mapping):
            raise TypeError(f"each layer must be a mapping, got {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"variable name must be a string, got {type(key).__name__}")
            if not _NAME_RE.fullmatch(key):
                raise EnvTemplateError(f"invalid variable name: {key!r}")
            _check_text(value, f"value of {key}")
        result.append(layer)
    return result


class _Resolver:
    def __init__(self, layers: list[Mapping[str, str]]) -> None:
        self._layers = layers
        self._cache: dict[str, str] = {}
        self._stack: list[str] = []
        self._missing: set[MissingReference] = set()

    def lookup(self, name: str) -> str | None:
        for layer in self._layers:
            if name in layer:
                return layer[name]
        return None

    def value_of(self, name: str) -> str | None:
        if name in self._cache:
            return self._cache[name]
        raw = self.lookup(name)
        if raw is None:
            return None
        if name in self._stack:
            cycle = self._stack[self._stack.index(name) :] + [name]
            raise EnvCycleError(tuple(cycle))
        if len(self._stack) >= MAX_DEPTH:
            raise EnvTemplateError("reference chain exceeds maximum depth")
        self._stack.append(name)
        try:
            resolved = self.expand(_parse(raw), owner=name)
        finally:
            self._stack.pop()
        self._cache[name] = resolved
        return resolved

    def expand(self, segments: tuple[object, ...], owner: str) -> str:
        parts: list[str] = []
        for segment in segments:
            if isinstance(segment, _Literal):
                parts.append(segment.text)
                continue
            assert isinstance(segment, _Ref)
            value = self.value_of(segment.name)
            if value is None or value == "":
                if segment.default is not None:
                    value = self.expand(segment.default, owner)
                else:
                    value = ""
                    if self.lookup(segment.name) is None:
                        self._missing.add(MissingReference(owner, segment.name))
            parts.append(value)
        return "".join(parts)

    def missing(self) -> tuple[MissingReference, ...]:
        return tuple(sorted(self._missing, key=lambda item: (item.variable, item.reference)))


def _check_template(template: object) -> str:
    return _check_text(template, "template")


def expand_template(template: str, layers: Sequence[Mapping[str, str]] = ()) -> ExpandResult:
    """Expand ``template`` against ``layers`` (highest priority first).

    Returns an :class:`ExpandResult` whose ``missing`` field lists, sorted and
    without duplicates, the undefined names referenced without a default.
    """
    text = _check_template(template)
    resolver = _Resolver(_normalise_layers(layers))
    expanded = resolver.expand(_parse(text), owner="")
    missing = tuple(sorted({item.reference for item in resolver.missing()}))
    return ExpandResult(expanded, missing)


def resolve_env(layers: Sequence[Mapping[str, str]]) -> ResolvedEnv:
    """Resolve every variable defined in ``layers`` to its final value.

    The first layer defining a name supplies its template.  Values are returned
    in name order.  Raises :class:`EnvCycleError` on circular references and
    :class:`EnvTemplateError` on malformed templates.
    """
    normalised = _normalise_layers(layers)
    resolver = _Resolver(normalised)
    names: set[str] = set()
    for layer in normalised:
        names.update(layer.keys())
    values: dict[str, str] = {}
    for name in sorted(names):
        resolved = resolver.value_of(name)
        assert resolved is not None
        values[name] = resolved
    return ResolvedEnv(values, resolver.missing())
