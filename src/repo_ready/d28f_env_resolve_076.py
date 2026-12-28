"""Resolve layered environment variable templates (variant d28f-076).

Layers are mappings of variable names to template strings.  They are merged
in order, so a key in a later layer overrides the same key in an earlier one.
Every merged value is then expanded against the merged set:

* ``${NAME}`` is replaced by the resolved value of ``NAME``.
* ``${NAME:-default}`` uses ``default`` when ``NAME`` is undefined or resolves
  to the empty string.  The default may itself contain references and is only
  expanded when it is used.
* ``$$`` produces a literal ``$``; any other ``$`` is kept as-is.

References that form a cycle raise :class:`CycleError`.  References to
undefined names without a default raise :class:`MissingVariableError` in
strict mode, or expand to the empty string and are reported in
:attr:`Resolution.missing` otherwise.  Results and diagnostics are ordered
by name so output is deterministic regardless of input ordering.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "CycleError",
    "EnvResolveError",
    "MissingVariable",
    "MissingVariableError",
    "Resolution",
    "TemplateSyntaxError",
    "resolve_env",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for template resolution failures."""


class TemplateSyntaxError(EnvResolveError):
    """A template value is malformed."""

    def __init__(self, key: str, position: int, reason: str) -> None:
        super().__init__(f"invalid template for {key!r} at offset {position}: {reason}")
        self.key = key
        self.position = position
        self.reason = reason


class CycleError(EnvResolveError):
    """Variables reference each other in a loop."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("reference cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True, order=True)
class MissingVariable:
    """An undefined variable referenced without a default."""

    name: str
    referenced_by: str


class MissingVariableError(EnvResolveError):
    """Strict resolution found references to undefined variables."""

    def __init__(self, missing: tuple[MissingVariable, ...]) -> None:
        details = ", ".join(f"{item.name} (referenced by {item.referenced_by})" for item in missing)
        super().__init__(f"undefined variables: {details}")
        self.missing = missing


@dataclass(frozen=True)
class Resolution:
    """Outcome of :func:`resolve_env`.

    ``values`` holds every resolved variable, ``sources`` the index of the
    layer that supplied each variable, and ``missing`` the undefined
    references (always empty in strict mode).
    """

    values: dict[str, str]
    sources: dict[str, int]
    missing: tuple[MissingVariable, ...] = ()


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[str | _Ref, ...] | None


_Parts = tuple[str | _Ref, ...]


def resolve_env(layers: Sequence[Mapping[str, str]], *, strict: bool = True) -> Resolution:
    """Merge ``layers`` (later wins) and expand every template value.

    Raises ``TypeError`` for inputs of the wrong type, ``ValueError`` for
    invalid variable names, :class:`TemplateSyntaxError` for malformed
    templates, :class:`CycleError` for reference loops and, when ``strict``
    is true, :class:`MissingVariableError` for undefined references.
    """
    if not isinstance(strict, bool):
        raise TypeError("strict must be a bool")
    merged, sources = _merge(layers)
    templates = {key: _parse(key, merged[key]) for key in sorted(merged)}

    resolved: dict[str, str] = {}
    missing: set[MissingVariable] = set()
    stack: list[str] = []

    def resolve_key(key: str) -> str:
        if key in resolved:
            return resolved[key]
        if key in stack:
            raise CycleError((*stack[stack.index(key) :], key))
        stack.append(key)
        resolved[key] = expand(templates[key], key)
        stack.pop()
        return resolved[key]

    def expand(parts: _Parts, owner: str) -> str:
        out: list[str] = []
        for part in parts:
            if isinstance(part, str):
                out.append(part)
                continue
            value = ""
            if part.name in templates:
                value = resolve_key(part.name)
            elif part.default is None:
                missing.add(MissingVariable(part.name, owner))
            if not value and part.default is not None:
                value = expand(part.default, owner)
            out.append(value)
        return "".join(out)

    for key in templates:
        resolve_key(key)

    diagnostics = tuple(sorted(missing))
    if strict and diagnostics:
        raise MissingVariableError(diagnostics)
    values = {key: resolved[key] for key in templates}
    return Resolution(values=values, sources=sources, missing=diagnostics)


def _merge(layers: Sequence[Mapping[str, str]]) -> tuple[dict[str, str], dict[str, int]]:
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    sources: dict[str, int] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layer {index} has a non-string key")
            if not _NAME_RE.fullmatch(key):
                raise ValueError(f"layer {index} has invalid variable name {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"layer {index} value for {key!r} must be a string")
            merged[key] = value
            sources[key] = index
    return dict(sorted(merged.items())), dict(sorted(sources.items()))


def _parse(key: str, text: str) -> _Parts:
    parts, _ = _parse_parts(key, text, 0, nested=False)
    return parts


def _parse_parts(key: str, text: str, pos: int, *, nested: bool) -> tuple[_Parts, int]:
    parts: list[str | _Ref] = []
    literal: list[str] = []

    def flush() -> None:
        if literal:
            parts.append("".join(literal))
            literal.clear()

    while pos < len(text):
        char = text[pos]
        if nested and char == "}":
            flush()
            return tuple(parts), pos
        if text.startswith("$$", pos):
            literal.append("$")
            pos += 2
        elif text.startswith("${", pos):
            flush()
            ref, pos = _parse_ref(key, text, pos)
            parts.append(ref)
        else:
            literal.append(char)
            pos += 1
    if nested:
        raise TemplateSyntaxError(key, pos, "unterminated default")
    flush()
    return tuple(parts), pos


def _parse_ref(key: str, text: str, start: int) -> tuple[_Ref, int]:
    match = _NAME_RE.match(text, start + 2)
    if match is None:
        raise TemplateSyntaxError(key, start, "expected variable name after '${'")
    name, pos = match.group(), match.end()
    if text.startswith("}", pos):
        return _Ref(name, None), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse_parts(key, text, pos + 2, nested=True)
        return _Ref(name, default), pos + 1
    if pos >= len(text):
        raise TemplateSyntaxError(key, start, "unterminated reference")
    raise TemplateSyntaxError(key, pos, f"unexpected character {text[pos]!r} in reference")
