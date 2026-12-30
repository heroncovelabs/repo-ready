"""Resolve layered environment variable templates (variant d30b-046).

``resolve_env`` takes a sequence of layers (mappings of variable name to
template string).  Later layers override earlier ones key by key, then every
template is expanded:

- ``${NAME}`` is replaced by the resolved value of ``NAME``;
- ``${NAME:-default}`` uses ``default`` when ``NAME`` is undefined or resolves
  to the empty string.  The default may itself contain references, so
  ``${A:-${B:-x}}`` works;
- ``$$`` is a literal ``$``.  Any other ``$`` is a syntax error.

A reference to an undefined name without a default is reported as a
:class:`MissingReference`; the referencing variable and everything depending on
it are left out of the resolved values.  Reference cycles raise
:class:`CycleError`.  Keys are processed in sorted order, so results and
diagnostics are deterministic.  Error messages name keys and offsets but never
echo values, which may be secret.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Union

__all__ = [
    "CycleError",
    "EnvResolveError",
    "MissingKeyError",
    "MissingReference",
    "Resolution",
    "TemplateSyntaxError",
    "merge_layers",
    "resolve_env",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for every error raised by this module."""


class TemplateSyntaxError(EnvResolveError):
    """A template is malformed; ``offset`` is the 0-based character index."""

    def __init__(self, key: str, offset: int, reason: str) -> None:
        super().__init__(f"{key}: {reason} at offset {offset}")
        self.key = key
        self.offset = offset
        self.reason = reason


class CycleError(EnvResolveError):
    """References form a loop; ``cycle`` starts and ends with the same name."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("reference cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True, order=True)
class MissingReference:
    """``key``'s template references the undefined name ``reference``."""

    key: str
    reference: str


class MissingKeyError(EnvResolveError):
    """Raised by ``resolve_env(..., strict=True)`` when references are missing."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        details = ", ".join(f"{m.key} -> {m.reference}" for m in missing)
        super().__init__(f"missing references: {details}")
        self.missing = missing


@dataclass(frozen=True)
class Resolution:
    """Result of :func:`resolve_env`.

    ``values`` maps every fully resolved key to its value, in sorted key order.
    ``missing`` lists each undefined reference (sorted by key, then reference)
    and ``unresolved`` lists the sorted keys that could not be resolved because
    of them, directly or through another variable.
    """

    values: Mapping[str, str]
    missing: tuple[MissingReference, ...]
    unresolved: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.missing


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Part, ...] | None


_Part = Union[str, _Ref]


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Validate ``layers`` and merge them, later layers winning, in sorted key order."""
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping")
        for key, value in layer.items():
            if not isinstance(key, str) or _NAME_RE.fullmatch(key) is None:
                raise EnvResolveError(f"layer {index} has an invalid variable name: {key!r}")
            if not isinstance(value, str):
                raise EnvResolveError(f"layer {index}: value of {key} must be a string")
            if "\x00" in value:
                raise EnvResolveError(f"layer {index}: value of {key} contains a NUL character")
            merged[key] = value
    return dict(sorted(merged.items()))


def resolve_env(layers: Sequence[Mapping[str, str]], *, strict: bool = False) -> Resolution:
    """Merge ``layers`` and expand every template; see the module docstring.

    With ``strict=True`` a :class:`MissingKeyError` is raised instead of
    returning a resolution that has missing references.  Templates nested or
    chained too deeply for the interpreter raise :class:`EnvResolveError`.
    """
    if not isinstance(strict, bool):
        raise EnvResolveError("strict must be a bool")
    merged = merge_layers(layers)
    try:
        templates = {key: _parse_template(key, value) for key, value in merged.items()}
        resolver = _Resolver(templates)
        resolved = {key: resolver.resolve(key) for key in templates}
    except RecursionError:
        raise EnvResolveError("templates are nested or chained too deeply") from None
    missing = tuple(sorted(resolver.missing))
    if strict and missing:
        raise MissingKeyError(missing)
    return Resolution(
        values=MappingProxyType({k: v for k, v in resolved.items() if v is not None}),
        missing=missing,
        unresolved=tuple(k for k, v in resolved.items() if v is None),
    )


def _parse_template(key: str, text: str) -> tuple[_Part, ...]:
    parts, _ = _parse_parts(key, text, 0, nested=False)
    return parts


def _parse_parts(key: str, text: str, pos: int, *, nested: bool) -> tuple[tuple[_Part, ...], int]:
    """Parse from ``pos`` up to the end of ``text`` or, when ``nested``, a closing ``}``."""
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
        follower = text[pos + 1 : pos + 2]
        if follower == "$":
            literal.append("$")
            pos += 2
            continue
        if follower != "{":
            raise TemplateSyntaxError(key, pos, "'$' must be followed by '{' or '$'")
        if literal:
            parts.append("".join(literal))
            literal = []
        ref, pos = _parse_ref(key, text, pos + 2)
        parts.append(ref)
    if literal:
        parts.append("".join(literal))
    return tuple(parts), pos


def _parse_ref(key: str, text: str, pos: int) -> tuple[_Ref, int]:
    """Parse ``NAME}`` or ``NAME:-default}`` starting just after ``${``."""
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise TemplateSyntaxError(key, pos, "expected a variable name")
    name, pos = match.group(), match.end()
    default: tuple[_Part, ...] | None = None
    if text.startswith(":-", pos):
        default, pos = _parse_parts(key, text, pos + 2, nested=True)
    if pos >= len(text):
        raise TemplateSyntaxError(key, pos, "unterminated '${'")
    if text[pos] != "}":
        raise TemplateSyntaxError(key, pos, "expected '}' or ':-'")
    return _Ref(name, default), pos + 1


class _Resolver:
    def __init__(self, templates: Mapping[str, tuple[_Part, ...]]) -> None:
        self._templates = templates
        self._resolved: dict[str, str | None] = {}
        self._stack: list[str] = []
        self.missing: set[MissingReference] = set()

    def resolve(self, key: str) -> str | None:
        """Return the value of ``key``, or ``None`` if it depends on a missing name."""
        if key in self._resolved:
            return self._resolved[key]
        if key in self._stack:
            raise CycleError(tuple(self._stack[self._stack.index(key) :]) + (key,))
        self._stack.append(key)
        value = self._render(key, self._templates[key])
        self._stack.pop()
        self._resolved[key] = value
        return value

    def _render(self, owner: str, parts: tuple[_Part, ...]) -> str | None:
        out: list[str] = []
        complete = True
        for part in parts:
            if isinstance(part, str):
                out.append(part)
                continue
            if part.name in self._templates:
                value = self.resolve(part.name)
                if value == "" and part.default is not None:
                    value = self._render(owner, part.default)
            elif part.default is not None:
                value = self._render(owner, part.default)
            else:
                self.missing.add(MissingReference(owner, part.name))
                value = None
            if value is None:
                complete = False
            else:
                out.append(value)
        return "".join(out) if complete else None
