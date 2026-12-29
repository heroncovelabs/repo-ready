"""Resolve layered environment variable templates (variant d29a-246).

Templates use the shell-like forms below:

- ``${NAME}``            the value of ``NAME``; an error if it is not defined;
- ``${NAME:-DEFAULT}``   the value of ``NAME`` when it is defined and non-empty,
                         otherwise ``DEFAULT`` (which may itself contain
                         references);
- ``$$``                 a literal ``$``.

A lone ``$`` that does not start a reference is kept literally.

Layers are ordered mappings searched from first to last; the first layer that
defines a name decides its raw value.  A value is itself a template, so names
are expanded recursively.  Recursion that loops back to a name already being
expanded raises :class:`CycleError`; a reference that cannot be satisfied raises
:class:`MissingKeyError` carrying the chain of names that led to it.

The module is pure standard library and never reads ``os.environ``; callers pass
the mappings explicitly.  All public functions validate their arguments before
doing any work and raise :class:`TypeError` for wrong types and
:class:`EnvResolveError` (a :class:`ValueError`) for malformed content.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "MAX_DEPTH",
    "CycleError",
    "EnvResolveError",
    "MissingKeyError",
    "ResolvedEnv",
    "TemplateSyntaxError",
    "resolve_env",
    "resolve_template",
]

MAX_DEPTH = 64
"""Maximum number of nested expansions or nested template references."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for malformed templates, layers and unresolved references."""


class TemplateSyntaxError(EnvResolveError):
    """A template is malformed; ``position`` is the offending index."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


class MissingKeyError(EnvResolveError):
    """A referenced name is undefined and has no default.

    ``key`` is the missing name; ``path`` is the chain of names being expanded
    when it was referenced, outermost first (empty for a top-level template).
    """

    def __init__(self, key: str, path: tuple[str, ...]) -> None:
        self.key = key
        self.path = path
        via = " -> ".join(path) if path else "<template>"
        super().__init__(f"missing environment key {key!r} referenced via {via}")


class CycleError(EnvResolveError):
    """Expansion looped back to a name already being expanded.

    ``cycle`` lists the names from the first occurrence of the repeated name to
    the repeat, e.g. ``("A", "B", "A")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cycle detected: " + " -> ".join(cycle))


@dataclass(frozen=True)
class ResolvedEnv:
    """Fully expanded environment, sorted by name and free of duplicates."""

    values: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.values, tuple):
            raise TypeError("values must be a tuple of (name, value) pairs")
        previous: str | None = None
        for item in self.values:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError("each value must be a (name, value) pair")
            name, value = item
            if not isinstance(name, str) or not isinstance(value, str):
                raise TypeError("names and values must be strings")
            if _NAME_RE.fullmatch(name) is None:
                raise EnvResolveError(f"invalid environment key name: {name!r}")
            if previous is not None and name <= previous:
                raise EnvResolveError("values must be sorted by name without duplicates")
            previous = name

    def as_dict(self) -> dict[str, str]:
        """Return the resolved values as a new ``dict``."""
        return dict(self.values)


# A parsed template is a list of literal strings and references.
_Node = Union[str, "_Ref"]


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Node, ...] | None


def _parse(template: str, pos: int, in_default: bool, depth: int) -> tuple[list[_Node], int]:
    """Parse nodes from ``pos``; inside a default, stop before an unmatched ``}``."""
    if depth > MAX_DEPTH:
        raise TemplateSyntaxError("template nesting is too deep", pos)
    nodes: list[_Node] = []
    literal: list[str] = []
    n = len(template)

    def flush() -> None:
        if literal:
            nodes.append("".join(literal))
            literal.clear()

    while pos < n:
        ch = template[pos]
        if ch == "$" and pos + 1 < n and template[pos + 1] == "$":
            literal.append("$")
            pos += 2
        elif ch == "$" and pos + 1 < n and template[pos + 1] == "{":
            flush()
            ref, pos = _parse_ref(template, pos + 2, depth)
            nodes.append(ref)
        elif ch == "}" and in_default:
            break
        else:
            literal.append(ch)
            pos += 1
    flush()
    if in_default and pos >= n:
        raise TemplateSyntaxError("unterminated default value", n)
    return nodes, pos


def _parse_ref(template: str, pos: int, depth: int) -> tuple[_Ref, int]:
    """Parse a reference whose name starts at ``pos`` (just after ``${``)."""
    match = _NAME_RE.match(template, pos)
    if match is None:
        raise TemplateSyntaxError("expected a variable name after '${'", pos)
    name = match.group(0)
    after = match.end()
    if template.startswith("}", after):
        return _Ref(name, None), after + 1
    if template.startswith(":-", after):
        default_nodes, end = _parse(template, after + 2, True, depth + 1)
        # _parse stops only at an unmatched '}' (or at the end, which raises).
        return _Ref(name, tuple(default_nodes)), end + 1
    raise TemplateSyntaxError(f"expected '}}' or ':-' after variable {name!r}", after)


def _parse_template(template: str) -> tuple[_Node, ...]:
    nodes, _ = _parse(template, 0, False, 0)
    return tuple(nodes)


def _check_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for name, value in layer.items():
            if not isinstance(name, str):
                raise TypeError(f"layer {index} has a non-string key: {name!r}")
            if _NAME_RE.fullmatch(name) is None:
                raise EnvResolveError(f"layer {index} has an invalid key name: {name!r}")
            if not isinstance(value, str):
                raise TypeError(f"layer {index} value for {name!r} must be a string")
        checked.append(layer)
    return tuple(checked)


def _lookup(layers: tuple[Mapping[str, str], ...], name: str) -> str | None:
    for layer in layers:
        if name in layer:
            return layer[name]
    return None


def _eval(nodes: tuple[_Node, ...], layers: tuple[Mapping[str, str], ...],
          path: tuple[str, ...]) -> str:
    parts: list[str] = []
    for node in nodes:
        if isinstance(node, str):
            parts.append(node)
        else:
            parts.append(_resolve_ref(node, layers, path))
    return "".join(parts)


def _resolve_ref(ref: _Ref, layers: tuple[Mapping[str, str], ...],
                 path: tuple[str, ...]) -> str:
    name = ref.name
    if name in path:
        start = path.index(name)
        raise CycleError(path[start:] + (name,))
    if len(path) >= MAX_DEPTH:
        raise EnvResolveError(f"expansion deeper than {MAX_DEPTH} levels via {' -> '.join(path)}")
    raw = _lookup(layers, name)
    if raw is not None:
        value = _eval(_parse_template(raw), layers, path + (name,))
        if value != "" or ref.default is None:
            return value
    if ref.default is not None:
        return _eval(ref.default, layers, path)
    raise MissingKeyError(name, path)


def resolve_template(template: str, layers: Sequence[Mapping[str, str]]) -> str:
    """Expand ``template`` against ``layers`` (first layer has precedence).

    Raises :class:`TemplateSyntaxError` for malformed templates,
    :class:`MissingKeyError` for references that are undefined and have no
    default, and :class:`CycleError` for circular references.
    """
    if not isinstance(template, str):
        raise TypeError(f"template must be a str, got {type(template).__name__}")
    checked = _check_layers(layers)
    return _eval(_parse_template(template), checked, ())


def resolve_env(layers: Sequence[Mapping[str, str]]) -> ResolvedEnv:
    """Expand every name defined in any layer and return them sorted by name.

    Names are processed in sorted order, so the first error reported is
    deterministic.
    """
    checked = _check_layers(layers)
    names = sorted({name for layer in checked for name in layer})
    values: list[tuple[str, str]] = []
    for name in names:
        value = _resolve_ref(_Ref(name, None), checked, ())
        values.append((name, value))
    return ResolvedEnv(tuple(values))
