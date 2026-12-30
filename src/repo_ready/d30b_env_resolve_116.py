"""Resolve layered environment variable templates of the form ``${VAR:-default}``.

Templates are plain strings.  A reference is written ``${NAME}`` or
``${NAME:-default}``; the default may itself contain references.  A literal
``$`` that is not followed by ``{`` is kept as-is, and a literal ``}`` outside
a reference is kept as-is.

:func:`resolve_env` takes a sequence of template *layers* (mappings of name to
template; later layers override earlier ones) and an optional *environment*
mapping.  Environment values take precedence over templates and are used
verbatim (they are not expanded).  Each template key is resolved to a string,
and the result is a dict sorted by key.

Failures raise :class:`EnvResolveError` subclasses:

- :class:`TemplateSyntaxError` for malformed templates;
- :class:`CyclicReferenceError` when references form a cycle;
- :class:`MissingVariableError` listing every undefined reference that has no
  default, sorted by name and then by the template that referenced it.

Wrong argument types raise :class:`TypeError`.  Error messages name variables
and template keys but never include values, so secrets are not echoed.

The module is pure standard library and performs no I/O.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CyclicReferenceError",
    "EnvResolveError",
    "MissingVariableError",
    "Reference",
    "TemplateSyntaxError",
    "TemplatePart",
    "parse_template",
    "resolve_env",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DEFAULT_OPERATOR = ":-"
_OPEN = "${"
_CLOSE = "}"


class EnvResolveError(ValueError):
    """Base class for every domain error raised by this module."""


class TemplateSyntaxError(EnvResolveError):
    """A template is malformed.  ``position`` is the offset in the template text."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at offset {position}")
        self.position = position


class CyclicReferenceError(EnvResolveError):
    """Variable references form a cycle.  ``cycle`` is e.g. ``("A", "B", "A")``."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("cyclic variable reference: " + " -> ".join(cycle))
        self.cycle = cycle


class MissingVariableError(EnvResolveError):
    """Undefined variables without defaults.

    ``missing`` holds ``(variable, referenced_by)`` pairs, sorted and unique.
    """

    def __init__(self, missing: tuple[tuple[str, str], ...]) -> None:
        described = ", ".join(f"{name!r} (referenced by {by!r})" for name, by in missing)
        super().__init__("undefined variables without defaults: " + described)
        self.missing = missing


def _is_name(value: str) -> bool:
    return _NAME_RE.fullmatch(value) is not None


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when no default operator was written.  An empty
    tuple is a real (empty) default.
    """

    name: str
    default: tuple[TemplatePart, ...] | None = None

    def __post_init__(self) -> None:
        if type(self.name) is not str:
            raise TypeError("Reference.name must be a str")
        if not _is_name(self.name):
            raise EnvResolveError(f"invalid variable name: {self.name!r}")
        if self.default is not None:
            if type(self.default) is not tuple:
                raise TypeError("Reference.default must be a tuple or None")
            for part in self.default:
                if type(part) is not str and type(part) is not Reference:
                    raise TypeError("Reference.default parts must be str or Reference")


TemplatePart = str | Reference


def parse_template(text: str) -> tuple[TemplatePart, ...]:
    """Parse ``text`` into a tuple of literal ``str`` pieces and :class:`Reference` objects."""
    if type(text) is not str:
        raise TypeError("template must be a str")
    parts, _ = _parse_parts(text, 0, nested=False)
    return parts


def _parse_parts(text: str, start: int, nested: bool) -> tuple[tuple[TemplatePart, ...], int]:
    parts: list[TemplatePart] = []
    buf: list[str] = []
    i = start
    n = len(text)
    while i < n:
        if text.startswith(_OPEN, i):
            if buf:
                parts.append("".join(buf))
                buf = []
            reference, i = _parse_reference(text, i)
            parts.append(reference)
        elif nested and text[i] == _CLOSE:
            break
        else:
            buf.append(text[i])
            i += 1
    if buf:
        parts.append("".join(buf))
    return tuple(parts), i


def _parse_reference(text: str, open_at: int) -> tuple[Reference, int]:
    """Parse a reference whose ``${`` starts at ``open_at``; return it and the end offset."""
    start = open_at + len(_OPEN)
    match = _NAME_RE.match(text, start)
    if match is None:
        raise TemplateSyntaxError("expected a variable name", start)
    name = match.group(0)
    i = match.end()
    if i >= len(text):
        raise TemplateSyntaxError("unterminated variable reference", open_at)
    if text[i] == _CLOSE:
        return Reference(name, None), i + 1
    if text.startswith(_DEFAULT_OPERATOR, i):
        default, j = _parse_parts(text, i + len(_DEFAULT_OPERATOR), nested=True)
        if j >= len(text):
            raise TemplateSyntaxError("unterminated variable reference", open_at)
        return Reference(name, default), j + 1
    raise TemplateSyntaxError("expected '}' or ':-' after variable name", i)


def _validate_layers(layers: Any) -> list[tuple[str, str]]:
    """Return ``(key, template)`` pairs in layer order, validating every record."""
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    records: list[tuple[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping")
        for key, value in layer.items():
            _check_name_and_value(key, value, f"layer {index}")
            records.append((key, value))
    return records


def _check_name_and_value(key: Any, value: Any, where: str) -> None:
    if type(key) is not str:
        raise TypeError(f"variable names in {where} must be str")
    if not _is_name(key):
        raise EnvResolveError(f"invalid variable name in {where}: {key!r}")
    if type(value) is not str:
        raise TypeError(f"value of {key!r} in {where} must be str")


def resolve_env(layers: Any, environ: Any = None) -> dict[str, str]:
    """Resolve template ``layers`` into a dict sorted by variable name.

    ``layers`` is a sequence of mappings from variable name to template; a
    later layer overrides an earlier one for the same name.  ``environ`` is an
    optional mapping of name to value; when a name is present there, that value
    is used verbatim instead of the template.  Only names defined by a template
    appear in the result.

    Raises :class:`TypeError` for wrong argument types,
    :class:`EnvResolveError` for invalid names, :class:`TemplateSyntaxError`,
    :class:`CyclicReferenceError` and :class:`MissingVariableError`.
    """
    merged: dict[str, str] = {}
    for key, value in _validate_layers(layers):
        merged[key] = value

    env: dict[str, str] = {}
    if environ is not None:
        if not isinstance(environ, Mapping):
            raise TypeError("environ must be a mapping or None")
        for key, value in environ.items():
            _check_name_and_value(key, value, "environ")
            env[key] = value

    templates = {key: parse_template(merged[key]) for key in sorted(merged)}
    resolved: dict[str, str] = {}
    stack: list[str] = []
    missing: set[tuple[str, str]] = set()

    def lookup(name: str) -> str | None:
        if name in env:
            return env[name]
        if name in resolved:
            return resolved[name]
        if name in stack:
            cycle = stack[stack.index(name) :] + [name]
            raise CyclicReferenceError(tuple(cycle))
        if name not in templates:
            return None
        stack.append(name)
        value = render(templates[name], owner=name)
        stack.pop()
        resolved[name] = value
        return value

    def render(parts: tuple[TemplatePart, ...], owner: str) -> str:
        pieces: list[str] = []
        for part in parts:
            if type(part) is str:
                pieces.append(part)
                continue
            value = lookup(part.name)
            if value is None:
                if part.default is None:
                    missing.add((part.name, owner))
                    value = ""
                else:
                    value = render(part.default, owner)
            pieces.append(value)
        return "".join(pieces)

    result: dict[str, str] = {}
    for key in sorted(templates):
        value = lookup(key)
        assert value is not None  # every key in ``templates`` is resolvable
        result[key] = value
    if missing:
        raise MissingVariableError(tuple(sorted(missing)))
    return result
