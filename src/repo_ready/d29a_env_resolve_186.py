"""Resolve layered environment variable templates.

Templates may contain references of the form ``${NAME}`` and
``${NAME:-default}``.  A reference is replaced by the value of ``NAME``;
when ``NAME`` is unset (or empty, for the ``:-`` form) the default is used.
Defaults may themselves contain references, and environment values may be
templates too, so they are expanded recursively.  Any text that is not part
of a reference (including a ``$`` not followed by ``{``) is copied verbatim.

Environments are given as one or more mappings ("layers").  Layers are merged
in order, so a later layer overrides an earlier one.  Every record of every
layer is validated, even records that a particular template never reads.

Errors are raised as subclasses of :class:`EnvResolveError` (a ``ValueError``).
Messages name variables and reference chains but never print values.

The module depends only on the standard library and is deterministic: the
merged result of :func:`resolve_environment` is sorted by key.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "EnvCycleError",
    "EnvInputError",
    "EnvMissingKeyError",
    "EnvResolveError",
    "EnvSyntaxError",
    "Reference",
    "merge_layers",
    "parse_template",
    "resolve_environment",
    "resolve_template",
]

DEFAULT_MAX_DEPTH = 32

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for every error raised by this module."""


class EnvInputError(EnvResolveError):
    """Raised when a layer or record is malformed (bad name, non-string value)."""


class EnvSyntaxError(EnvResolveError):
    """Raised when a template or environment value is not well-formed."""


class EnvMissingKeyError(EnvResolveError):
    """Raised when a variable without a default is unset.

    ``name`` is the missing variable; ``chain`` is the sequence of variables
    being expanded when it was needed, outermost first.
    """

    def __init__(self, name: str, chain: tuple[str, ...]) -> None:
        self.name = name
        self.chain = chain
        via = " -> ".join(chain) if chain else "<template>"
        super().__init__(f"missing environment variable {name!r} (while expanding {via})")


class EnvCycleError(EnvResolveError):
    """Raised when expansion refers back to a variable already being expanded.

    ``chain`` is the full reference path, starting and ending with the
    repeated variable name.
    """

    def __init__(self, chain: tuple[str, ...]) -> None:
        self.chain = chain
        super().__init__("cyclic environment reference: " + " -> ".join(chain))


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference inside a template.

    ``default`` is ``None`` for the plain form and a tuple of segments (text
    strings and nested :class:`Reference` objects) for the ``:-`` form.
    """

    name: str
    default: tuple[Segment, ...] | None = None


Segment = str | Reference


def _check_max_depth(max_depth: object) -> int:
    if type(max_depth) is not int:
        raise TypeError("max_depth must be an int")
    if max_depth < 1:
        raise EnvInputError("max_depth must be at least 1")
    return max_depth


def _check_text(template: object, what: str) -> str:
    if type(template) is not str:
        raise TypeError(f"{what} must be a str")
    return template


def _parse_at(text: str, pos: int, nested: bool) -> tuple[tuple[Segment, ...], int]:
    segments: list[Segment] = []
    literal: list[str] = []
    n = len(text)

    def flush() -> None:
        if literal:
            segments.append("".join(literal))
            literal.clear()

    while pos < n:
        if text.startswith("${", pos):
            flush()
            match = _NAME_RE.match(text, pos + 2)
            if match is None:
                raise EnvSyntaxError(f"invalid variable name at offset {pos + 2}")
            name = match.group(0)
            pos = match.end()
            if pos < n and text[pos] == "}":
                segments.append(Reference(name))
                pos += 1
            elif text.startswith(":-", pos):
                default, pos = _parse_at(text, pos + 2, nested=True)
                if pos >= n or text[pos] != "}":
                    raise EnvSyntaxError(f"unterminated reference to {name!r}")
                segments.append(Reference(name, default))
                pos += 1
            else:
                raise EnvSyntaxError(f"malformed reference to {name!r} at offset {pos}")
        elif nested and text[pos] == "}":
            break
        else:
            literal.append(text[pos])
            pos += 1
    flush()
    if nested and pos >= n:
        raise EnvSyntaxError("unterminated default value (missing '}')")
    return tuple(segments), pos


def parse_template(template: str) -> tuple[Segment, ...]:
    """Split ``template`` into literal text and :class:`Reference` segments.

    Raises :class:`EnvSyntaxError` for an unterminated reference, an invalid
    variable name, or a reference that is neither ``${NAME}`` nor
    ``${NAME:-...}``.
    """
    text = _check_text(template, "template")
    segments, _ = _parse_at(text, 0, nested=False)
    return segments


def _validate_layers(layers: object) -> list[Mapping[str, str]]:
    if isinstance(layers, Mapping):
        layer_list: list[object] = [layers]
    elif isinstance(layers, (list, tuple)):
        layer_list = list(layers)
    else:
        raise TypeError("layers must be a mapping or a list/tuple of mappings")

    validated: list[Mapping[str, str]] = []
    for index, layer in enumerate(layer_list):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping")
        for key, value in layer.items():
            if type(key) is not str or _NAME_RE.fullmatch(key) is None:
                raise EnvInputError(f"layer {index} has an invalid variable name")
            if type(value) is not str:
                raise EnvInputError(f"layer {index} value for {key!r} must be a str")
        validated.append(layer)
    return validated


def merge_layers(layers: Mapping[str, str] | Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Merge layers in order; later layers override earlier ones.

    Returns a new dict sorted by variable name.  Every record of every layer
    is validated first.
    """
    merged: dict[str, str] = {}
    for layer in _validate_layers(layers):
        merged.update(layer)
    return {key: merged[key] for key in sorted(merged)}


def _expand(
    segments: tuple[Segment, ...],
    env: Mapping[str, str],
    chain: tuple[str, ...],
    max_depth: int,
) -> str:
    parts: list[str] = []
    for segment in segments:
        if isinstance(segment, str):
            parts.append(segment)
        else:
            parts.append(_lookup(segment, env, chain, max_depth))
    return "".join(parts)


def _lookup(
    ref: Reference,
    env: Mapping[str, str],
    chain: tuple[str, ...],
    max_depth: int,
) -> str:
    name = ref.name
    if name in chain:
        raise EnvCycleError((*chain[chain.index(name) :], name))
    if len(chain) >= max_depth:
        raise EnvResolveError(f"reference depth exceeds {max_depth} at {name!r}")

    inner_chain = (*chain, name)
    value = env.get(name)
    if value is not None and not (value == "" and ref.default is not None):
        return _expand(parse_template(value), env, inner_chain, max_depth)
    if ref.default is not None:
        return _expand(ref.default, env, inner_chain, max_depth)
    raise EnvMissingKeyError(name, chain)


def resolve_template(
    template: str,
    layers: Mapping[str, str] | Sequence[Mapping[str, str]],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> str:
    """Expand every reference in ``template`` against the merged ``layers``.

    Raises :class:`EnvMissingKeyError` for an unset variable without a
    default, :class:`EnvCycleError` for a self-referencing chain,
    :class:`EnvSyntaxError` for malformed templates, and
    :class:`EnvInputError` for malformed layer records.  ``TypeError`` is
    raised for arguments of the wrong type.
    """
    text = _check_text(template, "template")
    depth = _check_max_depth(max_depth)
    env = merge_layers(layers)
    return _expand(parse_template(text), env, (), depth)


def resolve_environment(
    layers: Mapping[str, str] | Sequence[Mapping[str, str]],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> dict[str, str]:
    """Expand every variable in the merged ``layers``.

    Each variable's value is treated as a template.  The result maps each
    name to its fully expanded value, sorted by name.  Errors from any
    variable propagate, so a cycle anywhere in the environment is reported.
    """
    depth = _check_max_depth(max_depth)
    env = merge_layers(layers)
    resolved: dict[str, str] = {}
    for name in env:
        resolved[name] = _expand(parse_template(env[name]), env, (name,), depth)
    return resolved
