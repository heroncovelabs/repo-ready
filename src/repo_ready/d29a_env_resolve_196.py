"""Resolve layered environment variable templates such as ``${VAR:-default}``.

Syntax
------
- ``${NAME}`` expands to the value of ``NAME``.
- ``${NAME:-DEFAULT}`` expands to the value of ``NAME`` or to ``DEFAULT`` when
  ``NAME`` is undefined or its raw value is empty. ``DEFAULT`` may itself
  contain references, nested to at most :data:`MAX_NESTING`.
- A ``$`` that is not followed by ``{`` is literal text, and a ``}`` outside a
  reference is literal text.

Layers
------
``layers`` is a list or tuple of mappings from variable names to template
strings. Earlier layers take precedence: the first layer that defines a name
supplies its template. A template found in a layer is expanded with the same
layers, so values may reference other variables. Expansion that refers back
to a name already being expanded raises :class:`EnvCycleError`.

Errors
------
- Wrong argument types raise :class:`TypeError`.
- Invalid content raises a subclass of :class:`EnvResolveError`, which is a
  :class:`ValueError`: :class:`EnvSyntaxError` for malformed templates,
  :class:`EnvInvalidLayerError` for malformed layer records,
  :class:`EnvCycleError` for cyclic references and :class:`EnvMissingKeyError`
  for references that have no value and no default.

Missing keys are collected over the whole expansion, de-duplicated and listed
in order of first appearance. The module uses only the standard library.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "MAX_EXPANSION_DEPTH",
    "MAX_NESTING",
    "EnvCycleError",
    "EnvInvalidLayerError",
    "EnvMissingKeyError",
    "EnvResolution",
    "EnvResolveError",
    "EnvSyntaxError",
    "is_valid_name",
    "resolve_env",
]

MAX_NESTING = 32
"""Maximum depth of nested ``${...}`` defaults inside one template."""

MAX_EXPANSION_DEPTH = 128
"""Maximum depth of expansion, counting variable and default levels together."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for invalid environment template content."""


class EnvSyntaxError(EnvResolveError):
    """A template is malformed. ``position`` is the offset of the problem."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


class EnvInvalidLayerError(EnvResolveError):
    """A layer holds a record with an invalid variable name."""

    def __init__(self, layer_index: int, name: str) -> None:
        super().__init__(f"layer {layer_index} has invalid variable name {name!r}")
        self.layer_index = layer_index
        self.name = name


class EnvCycleError(EnvResolveError):
    """Variables reference each other in a cycle. ``chain`` ends where it repeats."""

    def __init__(self, chain: tuple[str, ...]) -> None:
        super().__init__("cyclic environment reference: " + " -> ".join(chain))
        self.chain = chain


class EnvMissingKeyError(EnvResolveError):
    """Variables are referenced without a value and without a default."""

    def __init__(self, keys: tuple[str, ...]) -> None:
        super().__init__("missing environment variables: " + ", ".join(keys))
        self.keys = keys


@dataclass(frozen=True)
class EnvResolution:
    """Result of a successful resolution.

    ``value`` is the expanded text. ``defaults_used`` lists, in order of first
    use, the names whose ``:-`` default was applied.
    """

    value: str
    defaults_used: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[object, ...] | None


def is_valid_name(name: object) -> bool:
    """Return True when ``name`` is a string usable as a variable name."""
    return isinstance(name, str) and _NAME_RE.fullmatch(name) is not None


def resolve_env(template: str, layers: Sequence[Mapping[str, str]] = ()) -> EnvResolution:
    """Expand ``template`` against ``layers`` (earlier layers win).

    Raises TypeError for wrong argument types, EnvInvalidLayerError for a
    malformed layer record, EnvSyntaxError for a malformed template,
    EnvCycleError for cyclic references and EnvMissingKeyError for missing
    keys without defaults.
    """
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    if not isinstance(layers, (list, tuple)):
        raise TypeError(f"layers must be a list or tuple, not {type(layers).__name__}")
    for index, layer in enumerate(layers):
        _validate_layer(index, layer)

    nodes, _ = _parse(template, 0, nested=False, depth=0)
    missing: list[str] = []
    defaults: list[str] = []
    value = _expand(nodes, layers, (), missing, defaults, 0)
    if missing:
        raise EnvMissingKeyError(tuple(missing))
    return EnvResolution(value=value, defaults_used=tuple(defaults))


def _validate_layer(index: int, layer: object) -> None:
    if not isinstance(layer, Mapping):
        raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
    for name, value in layer.items():
        if not isinstance(name, str):
            raise TypeError(f"layer {index} key must be str, not {type(name).__name__}")
        if not is_valid_name(name):
            raise EnvInvalidLayerError(index, name)
        if not isinstance(value, str):
            raise TypeError(
                f"layer {index} value for {name} must be str, not {type(value).__name__}"
            )


def _parse(text: str, pos: int, nested: bool, depth: int) -> tuple[tuple[object, ...], int]:
    """Parse nodes from ``pos``. Returns the nodes and the position after them.

    Nested parsing stops before the closing ``}``, which the caller consumes.
    """
    nodes: list[object] = []
    literal: list[str] = []
    length = len(text)
    while pos < length:
        if text.startswith("${", pos):
            if literal:
                nodes.append("".join(literal))
                literal = []
            ref, pos = _parse_ref(text, pos, depth)
            nodes.append(ref)
        elif nested and text[pos] == "}":
            break
        else:
            literal.append(text[pos])
            pos += 1
    if literal:
        nodes.append("".join(literal))
    if nested and pos >= length:
        raise EnvSyntaxError("unterminated default; expected '}'", length)
    return tuple(nodes), pos


def _parse_ref(text: str, start: int, depth: int) -> tuple[_Ref, int]:
    match = _NAME_RE.match(text, start + 2)
    if match is None:
        raise EnvSyntaxError("expected variable name after '${'", start + 2)
    name = match.group(0)
    pos = match.end()
    if text.startswith("}", pos):
        return _Ref(name, None), pos + 1
    if not text.startswith(":-", pos):
        raise EnvSyntaxError(f"expected '}}' or ':-' after {name!r}", pos)
    if depth + 1 > MAX_NESTING:
        raise EnvSyntaxError(f"defaults nested deeper than {MAX_NESTING}", start)
    default, pos = _parse(text, pos + 2, nested=True, depth=depth + 1)
    # _parse stops only at '}' when nested, or at the end (which raises).
    return _Ref(name, default), pos + 1


def _expand(
    nodes: tuple[object, ...],
    layers: Sequence[Mapping[str, str]],
    stack: tuple[str, ...],
    missing: list[str],
    defaults: list[str],
    depth: int,
) -> str:
    parts: list[str] = []
    for node in nodes:
        if isinstance(node, str):
            parts.append(node)
        else:
            assert isinstance(node, _Ref)
            parts.append(_expand_ref(node, layers, stack, missing, defaults, depth))
    return "".join(parts)


def _expand_ref(
    ref: _Ref,
    layers: Sequence[Mapping[str, str]],
    stack: tuple[str, ...],
    missing: list[str],
    defaults: list[str],
    depth: int,
) -> str:
    name = ref.name
    if name in stack:
        raise EnvCycleError((*stack, name))
    if depth >= MAX_EXPANSION_DEPTH:
        raise EnvResolveError(f"expansion nested deeper than {MAX_EXPANSION_DEPTH} levels")
    raw = _lookup(name, layers)
    if raw:
        nodes, _ = _parse(raw, 0, nested=False, depth=0)
        return _expand(nodes, layers, (*stack, name), missing, defaults, depth + 1)
    if raw is not None and ref.default is None:
        return ""
    if ref.default is not None:
        if name not in defaults:
            defaults.append(name)
        return _expand(ref.default, layers, stack, missing, defaults, depth + 1)
    if name not in missing:
        missing.append(name)
    return ""


def _lookup(name: str, layers: Sequence[Mapping[str, str]]) -> str | None:
    for layer in layers:
        if name in layer:
            return layer[name]
    return None
