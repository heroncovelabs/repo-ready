"""Resolve layered environment variable templates such as ``${VAR:-default}``.

Templates are plain strings. Supported syntax:

- ``${NAME}`` expands to the value of ``NAME``; it is an error if ``NAME`` is
  not defined in any layer.
- ``${NAME:-default}`` expands to the value of ``NAME`` when that value is
  non-empty, otherwise to ``default``. The default may itself contain
  references, and a value may reference other variables (layered templates).
- ``$$`` is a literal ``$``. A ``$`` that is not followed by ``{`` or ``$`` is
  literal text.

Layers are mappings searched in order: the first layer that defines a name
decides its value, even when that value is empty. Expansion is deterministic;
a variable that refers back to itself through values or defaults raises
``CycleError`` with the chain of names involved.

``resolve_template`` expands a template, ``missing_keys`` lists every
undefined variable without a default (sorted, with the reference path that
reached it) and ``find_references`` lists the variable names a template
mentions. Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "CycleError",
    "DEFAULT_MAX_DEPTH",
    "MissingKey",
    "MissingVariableError",
    "TemplateError",
    "TemplateSyntaxError",
    "find_references",
    "missing_keys",
    "resolve_template",
]

DEFAULT_MAX_DEPTH = 32

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class TemplateError(ValueError):
    """Base class for template and resolution errors."""


class TemplateSyntaxError(TemplateError):
    """The template text is malformed (bad name, unterminated reference, ...)."""


class MissingVariableError(TemplateError):
    """A variable without a default is not defined in any layer."""

    def __init__(self, name: str, path: tuple[str, ...]) -> None:
        self.name = name
        self.path = path
        super().__init__(f"undefined variable {name!r} (reference path: {' -> '.join(path)})")


class CycleError(TemplateError):
    """A variable refers back to itself through values or defaults."""

    def __init__(self, path: tuple[str, ...]) -> None:
        self.path = path
        super().__init__(f"cyclic variable reference: {' -> '.join(path)}")


@dataclass(frozen=True)
class MissingKey:
    """An undefined variable without a default, and the reference path that reached it."""

    name: str
    path: tuple[str, ...]


@dataclass(frozen=True)
class _Literal:
    text: str


@dataclass(frozen=True)
class _Ref:
    name: str
    default: Union[tuple["_Node", ...], None]


_Node = Union[_Literal, _Ref]


# ---------------------------------------------------------------- parsing

def _parse_nodes(text: str, start: int, in_default: bool) -> tuple[list[_Node], int]:
    nodes: list[_Node] = []
    buf: list[str] = []
    i = start
    n = len(text)

    def flush() -> None:
        if buf:
            nodes.append(_Literal("".join(buf)))
            buf.clear()

    while i < n:
        ch = text[i]
        if ch == "$" and i + 1 < n and text[i + 1] == "$":
            buf.append("$")
            i += 2
        elif ch == "$" and i + 1 < n and text[i + 1] == "{":
            flush()
            ref, i = _parse_ref(text, i + 2)
            nodes.append(ref)
        elif ch == "}" and in_default:
            break
        else:
            buf.append(ch)
            i += 1
    flush()
    if in_default and i >= n:
        raise TemplateSyntaxError(f"unterminated '${{' default starting before position {start}")
    return nodes, i


def _parse_ref(text: str, start: int) -> tuple[_Ref, int]:
    match = _NAME_RE.match(text, start)
    if match is None:
        raise TemplateSyntaxError(f"invalid variable name at position {start}")
    name = match.group(0)
    i = match.end()
    if i < len(text) and text[i] == "}":
        return _Ref(name, None), i + 1
    if text.startswith(":-", i):
        default, j = _parse_nodes(text, i + 2, in_default=True)
        return _Ref(name, tuple(default)), j + 1
    raise TemplateSyntaxError(f"expected '}}' or ':-' after variable {name!r} at position {i}")


def _parse(template: str) -> tuple[_Node, ...]:
    nodes, _ = _parse_nodes(template, 0, in_default=False)
    return tuple(nodes)


# ---------------------------------------------------------------- validation

def _validate_template(template: object) -> str:
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    return template


def _validate_max_depth(max_depth: object) -> int:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError(f"max_depth must be int, not {type(max_depth).__name__}")
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")
    return max_depth


def _validate_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, not {type(layers).__name__}")
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layers[{index}] must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layers[{index}] key must be str, not {type(key).__name__}")
            if _NAME_RE.fullmatch(key) is None:
                raise ValueError(f"layers[{index}] key {key!r} is not a valid variable name")
            if not isinstance(value, str):
                raise TypeError(f"layers[{index}][{key!r}] value must be str, not {type(value).__name__}")
        checked.append(layer)
    return tuple(checked)


# ---------------------------------------------------------------- evaluation

class _Evaluator:
    def __init__(self, layers: tuple[Mapping[str, str], ...], max_depth: int, collect: bool) -> None:
        self._layers = layers
        self._max_depth = max_depth
        self._collect = collect
        self._missing: list[MissingKey] = []
        # Memoized expansions are only valid when a route's missing-key paths need not be reported.
        self._expanded: dict[str, str] = {}

    @property
    def missing(self) -> list[MissingKey]:
        return self._missing

    def expand(self, nodes: tuple[_Node, ...], path: tuple[str, ...]) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, _Literal):
                parts.append(node.text)
            else:
                parts.append(self._ref(node, path))
        return "".join(parts)

    def _ref(self, ref: _Ref, path: tuple[str, ...]) -> str:
        if ref.name in path:
            raise CycleError((*path, ref.name))
        new_path = (*path, ref.name)
        if len(new_path) > self._max_depth:
            raise TemplateError(f"reference nesting exceeds max_depth={self._max_depth}: {' -> '.join(new_path)}")

        found, value = self._lookup(ref.name)
        if found and value != "":
            if self._collect:
                return self.expand(_parse_value(ref.name, value), new_path)
            if ref.name not in self._expanded:
                self._expanded[ref.name] = self.expand(_parse_value(ref.name, value), new_path)
            return self._expanded[ref.name]
        if ref.default is not None:
            return self.expand(ref.default, new_path)
        if found:
            return ""
        if self._collect:
            self._missing.append(MissingKey(ref.name, new_path))
            return ""
        raise MissingVariableError(ref.name, new_path)

    def _lookup(self, name: str) -> tuple[bool, str]:
        for layer in self._layers:
            if name in layer:
                return True, layer[name]
        return False, ""


def _parse_value(name: str, value: str) -> tuple[_Node, ...]:
    try:
        return _parse(value)
    except TemplateSyntaxError as exc:
        raise TemplateSyntaxError(f"value of variable {name!r} is malformed: {exc}") from None


# ---------------------------------------------------------------- public API

def resolve_template(
    template: str,
    layers: Sequence[Mapping[str, str]],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> str:
    """Expand ``template`` using ``layers`` (earlier layers take precedence).

    Raises ``TemplateSyntaxError`` for malformed text, ``MissingVariableError``
    for an undefined variable without a default, ``CycleError`` for a
    self-referencing variable, and ``TemplateError`` when nesting exceeds
    ``max_depth``. Wrong argument types raise ``TypeError``.
    """
    text = _validate_template(template)
    checked = _validate_layers(layers)
    depth = _validate_max_depth(max_depth)
    return _Evaluator(checked, depth, collect=False).expand(_parse(text), ())


def missing_keys(
    template: str,
    layers: Sequence[Mapping[str, str]],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> tuple[MissingKey, ...]:
    """Return every undefined variable without a default, sorted by name then path.

    Duplicates (the same name reached by the same path) are reported once.
    Syntax, cycle and depth errors are raised as in ``resolve_template``.
    """
    text = _validate_template(template)
    checked = _validate_layers(layers)
    depth = _validate_max_depth(max_depth)
    evaluator = _Evaluator(checked, depth, collect=True)
    evaluator.expand(_parse(text), ())
    unique = {(item.name, item.path): item for item in evaluator.missing}
    return tuple(unique[key] for key in sorted(unique))


def find_references(template: str) -> tuple[str, ...]:
    """Return the sorted, unique variable names mentioned in ``template``, including in defaults."""
    text = _validate_template(template)
    names: set[str] = set()

    def walk(nodes: tuple[_Node, ...]) -> None:
        for node in nodes:
            if isinstance(node, _Ref):
                names.add(node.name)
                if node.default is not None:
                    walk(node.default)

    walk(_parse(text))
    return tuple(sorted(names))
