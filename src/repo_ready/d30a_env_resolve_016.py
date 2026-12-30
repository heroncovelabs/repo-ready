"""Resolve layered environment variable templates.

Templates may contain placeholders of the form ``${NAME}`` or
``${NAME:-default}``.  A placeholder uses the value of ``NAME`` when it is set
to a non-empty value; otherwise the ``default`` is used (``:-`` semantics).

``resolve_value`` expands a single template against one mapping.
``resolve_layers`` merges several mappings (later layers win) and expands every
key of the merged result.  Values may reference other keys, so resolution is
recursive; reference cycles raise :class:`CycleError` and unresolvable
references raise :class:`MissingKeyError`.

Defaults are literal text: they may not contain ``{`` or ``}``.  Malformed
placeholders raise :class:`MalformedTemplateError`.  The module is pure
standard library and never reads or writes the process environment.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "CycleError",
    "EnvResolveError",
    "MalformedTemplateError",
    "MissingKeyError",
    "Placeholder",
    "resolve_layers",
    "resolve_value",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_BODY_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)(?::-([^{}]*))?\Z")


class EnvResolveError(ValueError):
    """Base class for all environment resolution errors."""


class MissingKeyError(EnvResolveError):
    """A placeholder without default refers to a key that is not defined."""

    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(f"missing environment key: {key}")


class CycleError(EnvResolveError):
    """Resolution revisited a key that is still being resolved."""

    def __init__(self, path: tuple[str, ...]) -> None:
        self.path = path
        super().__init__("cycle detected: " + " -> ".join(path))


class MalformedTemplateError(EnvResolveError):
    """A ``${...}`` placeholder is unterminated or syntactically invalid."""

    def __init__(self, template: str, position: int) -> None:
        self.template = template
        self.position = position
        super().__init__(f"malformed placeholder at offset {position}")


@dataclass(frozen=True)
class Placeholder:
    """A parsed ``${NAME}`` or ``${NAME:-default}`` placeholder."""

    name: str
    default: str | None = None


def _validate_env(env: object) -> dict[str, str]:
    if not isinstance(env, Mapping):
        raise TypeError("env must be a Mapping[str, str]")
    result: dict[str, str] = {}
    for key, value in env.items():
        if not isinstance(key, str) or _NAME_RE.match(key) is None:
            raise ValueError(f"invalid environment key: {key!r}")
        if not isinstance(value, str):
            raise TypeError(f"environment value for {key} must be str")
        result[key] = value
    return result


def _split(template: str) -> list[str | Placeholder]:
    parts: list[str | Placeholder] = []
    pos = 0
    while True:
        start = template.find("${", pos)
        if start == -1:
            break
        end = template.find("}", start + 2)
        if end == -1:
            raise MalformedTemplateError(template, start)
        match = _BODY_RE.match(template[start + 2 : end])
        if match is None:
            raise MalformedTemplateError(template, start)
        parts.append(template[pos:start])
        parts.append(Placeholder(match.group(1), match.group(2)))
        pos = end + 1
    parts.append(template[pos:])
    return parts


def _lookup(placeholder: Placeholder, env: Mapping[str, str], stack: tuple[str, ...]) -> str:
    name = placeholder.name
    if name in stack:
        index = stack.index(name)
        raise CycleError(stack[index:] + (name,))
    value = env.get(name)
    if value is not None:
        resolved = _expand(value, env, stack + (name,))
        if resolved != "" or placeholder.default is None:
            return resolved
    if placeholder.default is not None:
        return placeholder.default
    raise MissingKeyError(name)


def _expand(template: str, env: Mapping[str, str], stack: tuple[str, ...]) -> str:
    pieces: list[str] = []
    for part in _split(template):
        if isinstance(part, str):
            pieces.append(part)
        else:
            pieces.append(_lookup(part, env, stack))
    return "".join(pieces)


def resolve_value(template: str, env: Mapping[str, str]) -> str:
    """Expand ``template`` using the variables in ``env``.

    Raises TypeError for wrong argument types, ValueError for invalid
    environment keys, MissingKeyError, CycleError or MalformedTemplateError.
    """
    if not isinstance(template, str):
        raise TypeError("template must be str")
    merged = _validate_env(env)
    return _expand(template, merged, ())


def resolve_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Merge ``layers`` (later layers override earlier ones) and expand every key.

    Returns a new dict whose keys are sorted.  Raises TypeError when ``layers``
    is not a sequence of mappings, and the same errors as :func:`resolve_value`.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    for layer in layers:
        merged.update(_validate_env(layer))
    return {key: _expand(merged[key], merged, (key,)) for key in sorted(merged)}
