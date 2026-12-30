"""Resolve layered environment variable templates of the form ``${VAR:-default}``.

Layers are ordered mappings of ``NAME -> value``. When several layers define
the same name, the *last* layer wins. A value may reference other names with
``${NAME}`` (required) or ``${NAME:-default}`` (optional). As in POSIX shells,
``:-`` falls back to the default when the name is undefined *or* empty, and the
default text may itself contain references.

Errors (all subclasses of :class:`EnvResolveError`, itself a ``ValueError``):

- :class:`EnvTemplateSyntaxError` - malformed template text or name;
- :class:`EnvCycleError` - a name references itself, directly or indirectly;
- :class:`EnvMissingKeyError` - required names are undefined; every missing
  name is reported together with the name that referenced it.

Wrong argument types raise ``TypeError``. Only the standard library is used,
and every result is deterministic: names are processed in sorted order.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "EnvCycleError",
    "EnvMissingKeyError",
    "EnvRef",
    "EnvResolution",
    "EnvResolveError",
    "EnvTemplateSyntaxError",
    "MAX_NESTING_DEPTH",
    "parse_template",
    "resolve_env",
    "resolve_template",
]

MAX_NESTING_DEPTH = 64
"""Maximum number of names that may be resolved inside one another."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_OPEN = "${"
_DEFAULT_SEP = ":-"
_CLOSE = "}"


class EnvResolveError(ValueError):
    """Base class for all template and resolution errors."""


class EnvTemplateSyntaxError(EnvResolveError):
    """Raised for a malformed template, e.g. an unterminated ``${``."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


class EnvCycleError(EnvResolveError):
    """Raised when names reference each other in a loop.

    ``cycle`` lists the names along the loop, starting and ending with the
    same name, e.g. ``("A", "B", "A")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("cyclic reference: " + " -> ".join(cycle))
        self.cycle = cycle


class EnvMissingKeyError(EnvResolveError):
    """Raised when required names are undefined.

    ``missing`` holds ``(name, referenced_by)`` pairs in deterministic order.
    ``referenced_by`` is the resolved name whose template used the missing
    name, or ``"<template>"`` / ``"<request>"`` for top-level input.
    """

    def __init__(self, missing: tuple[tuple[str, str], ...]) -> None:
        described = ", ".join(f"{name} (referenced by {ref})" for name, ref in missing)
        super().__init__("missing environment keys: " + described)
        self.missing = missing


@dataclass(frozen=True)
class EnvRef:
    """A ``${name}`` or ``${name:-default}`` reference inside a template.

    ``default`` is ``None`` when no ``:-`` default was given; otherwise it is a
    parsed template (a tuple of ``str`` literals and nested :class:`EnvRef`).
    """

    name: str
    default: Union[tuple, None] = None


@dataclass(frozen=True)
class EnvResolution:
    """Resolved values as ``(name, value)`` pairs sorted by name."""

    values: tuple[tuple[str, str], ...]

    def as_dict(self) -> dict[str, str]:
        """Return the resolved values as a new ``dict``."""
        return dict(self.values)


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _check_name(name: object, *, what: str = "name") -> str:
    if not isinstance(name, str):
        raise TypeError(f"{what} must be a str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise ValueError(f"invalid {what} {name!r}: must match [A-Za-z_][A-Za-z0-9_]*")
    return name


def _check_template(template: object) -> str:
    if not isinstance(template, str):
        raise TypeError(f"template must be a str, not {type(template).__name__}")
    return template


def _check_layers(layers: object) -> tuple[Mapping, ...]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, not {type(layers).__name__}")
    checked = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            _check_name(key, what=f"key in layer {index}")
            if not isinstance(value, str):
                raise TypeError(
                    f"value for {key!r} in layer {index} must be a str, not {type(value).__name__}"
                )
        checked.append(layer)
    return tuple(checked)


def _merge(layers: tuple[Mapping, ...]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for layer in layers:
        merged.update(layer)
    return merged


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------


def _parse_nodes(text: str, pos: int, nested: bool) -> tuple[tuple, int]:
    """Parse literals and references starting at ``pos``.

    When ``nested`` is true, parsing stops at the ``}`` that closes the
    enclosing default and returns its position (not consumed).
    """
    nodes: list = []
    literal: list[str] = []

    def flush() -> None:
        if literal:
            nodes.append("".join(literal))
            literal.clear()

    while pos < len(text):
        if text.startswith(_OPEN, pos):
            flush()
            name_match = _NAME_RE.match(text, pos + len(_OPEN))
            if name_match is None:
                raise EnvTemplateSyntaxError("expected a variable name after '${'", pos)
            name = name_match.group(0)
            end = name_match.end()
            if text.startswith(_CLOSE, end):
                nodes.append(EnvRef(name, None))
                pos = end + len(_CLOSE)
            elif text.startswith(_DEFAULT_SEP, end):
                default, close = _parse_nodes(text, end + len(_DEFAULT_SEP), nested=True)
                nodes.append(EnvRef(name, default))
                pos = close + len(_CLOSE)
            else:
                raise EnvTemplateSyntaxError(f"expected '}}' or ':-' after '{name}'", end)
        elif nested and text.startswith(_CLOSE, pos):
            flush()
            return tuple(nodes), pos
        else:
            literal.append(text[pos])
            pos += 1

    if nested:
        raise EnvTemplateSyntaxError("unterminated '${' default", len(text))
    flush()
    return tuple(nodes), pos


def parse_template(template: str) -> tuple:
    """Parse ``template`` into literal ``str`` pieces and :class:`EnvRef` objects.

    A ``$`` that is not followed by ``{`` is literal text. Raises
    :class:`EnvTemplateSyntaxError` for an unterminated or malformed reference.
    """
    _check_template(template)
    nodes, _ = _parse_nodes(template, 0, nested=False)
    return nodes


# ---------------------------------------------------------------------------
# resolution
# ---------------------------------------------------------------------------


class _Resolver:
    def __init__(self, merged: dict[str, str]) -> None:
        self._merged = merged
        self._cache: dict[str, str] = {}
        self._stack: list[str] = []
        self._missing: list[tuple[str, str]] = []

    def name(self, name: str, referenced_by: str) -> str:
        """Resolve a defined name; records a missing name and returns ``""``."""
        if name in self._cache:
            return self._cache[name]
        if name in self._stack:
            cycle = tuple(self._stack[self._stack.index(name):]) + (name,)
            raise EnvCycleError(cycle)
        if name not in self._merged:
            self.add_missing(name, referenced_by)
            return ""
        if len(self._stack) >= MAX_NESTING_DEPTH:
            raise EnvResolveError(f"nesting deeper than {MAX_NESTING_DEPTH} while resolving {name!r}")
        self._stack.append(name)
        try:
            value = self.nodes(parse_template(self._merged[name]), name)
        finally:
            self._stack.pop()
        self._cache[name] = value
        return value

    def nodes(self, nodes: tuple, referenced_by: str) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, str):
                parts.append(node)
                continue
            if node.name not in self._merged:
                if node.default is None:
                    self.add_missing(node.name, referenced_by)
                    continue
                parts.append(self.nodes(node.default, referenced_by))
                continue
            value = self.name(node.name, referenced_by)
            if node.default is not None and value == "":
                value = self.nodes(node.default, referenced_by)
            parts.append(value)
        return "".join(parts)

    def add_missing(self, name: str, referenced_by: str) -> None:
        self._missing.append((name, referenced_by))

    def raise_if_missing(self) -> None:
        if self._missing:
            raise EnvMissingKeyError(tuple(self._missing))


def resolve_template(template: str, layers: Sequence[Mapping[str, str]] = ()) -> str:
    """Resolve one template against ``layers`` and return the string.

    Raises :class:`EnvMissingKeyError` listing every required name that is not
    defined, :class:`EnvCycleError` for a reference loop, and
    :class:`EnvTemplateSyntaxError` for malformed text.
    """
    _check_template(template)
    merged = _merge(_check_layers(layers))
    resolver = _Resolver(merged)
    nodes = parse_template(template)
    value = resolver.nodes(nodes, "<template>")
    resolver.raise_if_missing()
    return value


def resolve_env(
    layers: Sequence[Mapping[str, str]] = (),
    *,
    keys: Union[Sequence[str], None] = None,
) -> EnvResolution:
    """Resolve every defined name, or only ``keys`` when given.

    ``layers`` are merged with later layers overriding earlier ones. Each
    value is treated as a template. ``keys=None`` means "all defined names";
    an explicit empty sequence resolves nothing. A requested key that no layer
    defines is reported as missing. Duplicate requested keys are rejected.
    """
    checked = _check_layers(layers)
    merged = _merge(checked)

    if keys is None:
        requested = sorted(merged)
    else:
        if isinstance(keys, (str, bytes, bytearray)) or not isinstance(keys, Sequence):
            raise TypeError(f"keys must be a sequence of str or None, not {type(keys).__name__}")
        requested = [_check_name(key, what="key") for key in keys]
        if len(set(requested)) != len(requested):
            raise ValueError("keys must not contain duplicates")
        requested.sort()

    resolver = _Resolver(merged)
    results: list[tuple[str, str]] = []
    for name in requested:
        if name not in merged:
            resolver.add_missing(name, "<request>")
            continue
        results.append((name, resolver.name(name, "<request>")))
    resolver.raise_if_missing()
    return EnvResolution(values=tuple(results))
