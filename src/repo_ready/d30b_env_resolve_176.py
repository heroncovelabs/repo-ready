"""Resolve layered environment variable templates (variant d30b-176).

Layers are mappings of variable names to template strings; later layers
override earlier ones. Templates support:

- ``${NAME}``: the resolved value of ``NAME`` (required);
- ``${NAME:-default}``: the resolved value of ``NAME`` if it is set and
  non-empty, otherwise ``default`` (which may itself contain templates and is
  only evaluated when used);
- ``$$``: a literal ``$``.

Any other use of ``$`` is a syntax error. Names must match
``[A-Za-z_][A-Za-z0-9_]*``. Reference cycles raise :class:`CycleError`; all
missing required references are collected and reported together in a
:class:`MissingKeyError`. Results are ordered by variable name.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
TEMPLATE_REFERRER = "<template>"

_NAME_RE = re.compile(NAME_PATTERN)


class EnvResolveError(ValueError):
    """Base error for invalid input or unresolvable templates."""


class TemplateSyntaxError(EnvResolveError):
    """A template string is malformed."""


class CycleError(EnvResolveError):
    """Variables reference each other in a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("reference cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class MissingKey:
    """A required variable that no layer defines, and who referenced it."""

    name: str
    referenced_by: tuple[str, ...]


class MissingKeyError(EnvResolveError):
    """One or more required variables are not defined in any layer."""

    def __init__(self, missing: tuple[MissingKey, ...]) -> None:
        self.missing = missing
        details = "; ".join(
            f"{item.name} (referenced by {', '.join(item.referenced_by)})" for item in missing
        )
        super().__init__(f"missing variables: {details}")


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Node, ...] | None


_Node = str | _Ref


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Return the validated raw templates of ``layers``, later layers winning.

    The result is ordered by variable name.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvResolveError(f"layers must be a sequence of mappings, got {type(layers).__name__}")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for name, value in layer.items():
            _check_name(name, f"layer {index}")
            if not isinstance(value, str):
                raise EnvResolveError(
                    f"layer {index}: value of {name} must be a string, got {type(value).__name__}"
                )
            merged[name] = value
    return dict(sorted(merged.items()))


def resolve_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Return every variable of ``layers`` fully resolved, ordered by name."""
    resolver = _Resolver(merge_layers(layers))
    values = {name: resolver.resolve(name) for name in resolver.templates}
    resolver.raise_missing()
    return values


def expand_template(template: str, layers: Sequence[Mapping[str, str]] = ()) -> str:
    """Return ``template`` expanded against the variables of ``layers``."""
    if not isinstance(template, str):
        raise EnvResolveError(f"template must be a string, got {type(template).__name__}")
    resolver = _Resolver(merge_layers(layers))
    value = resolver.evaluate(_parse(template), TEMPLATE_REFERRER)
    resolver.raise_missing()
    return value


def _check_name(name: object, where: str) -> None:
    if not isinstance(name, str):
        raise EnvResolveError(f"{where}: variable name must be a string, got {type(name).__name__}")
    if not _NAME_RE.fullmatch(name):
        raise EnvResolveError(f"{where}: invalid variable name {name!r}")


class _Resolver:
    def __init__(self, templates: dict[str, str]) -> None:
        self.templates = templates
        self._parsed: dict[str, tuple[_Node, ...]] = {}
        self._resolved: dict[str, str] = {}
        self._stack: list[str] = []
        self._missing: dict[str, set[str]] = {}

    def resolve(self, name: str) -> str:
        if name in self._resolved:
            return self._resolved[name]
        if name in self._stack:
            raise CycleError((*self._stack[self._stack.index(name) :], name))
        if name not in self._parsed:
            try:
                self._parsed[name] = _parse(self.templates[name])
            except TemplateSyntaxError as error:
                raise TemplateSyntaxError(f"{name}: {error}") from None
        self._stack.append(name)
        value = self.evaluate(self._parsed[name], name)
        self._stack.pop()
        self._resolved[name] = value
        return value

    def evaluate(self, nodes: tuple[_Node, ...], referrer: str) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, str):
                parts.append(node)
                continue
            value = self.resolve(node.name) if node.name in self.templates else ""
            if not value and node.default is not None:
                value = self.evaluate(node.default, referrer)
            elif node.name not in self.templates and node.default is None:
                self._missing.setdefault(node.name, set()).add(referrer)
            parts.append(value)
        return "".join(parts)

    def raise_missing(self) -> None:
        if self._missing:
            raise MissingKeyError(
                tuple(
                    MissingKey(name, tuple(sorted(referrers)))
                    for name, referrers in sorted(self._missing.items())
                )
            )


def _parse(text: str) -> tuple[_Node, ...]:
    nodes, _ = _parse_nodes(text, 0, in_default=False)
    return nodes


def _parse_nodes(text: str, pos: int, *, in_default: bool) -> tuple[tuple[_Node, ...], int]:
    nodes: list[_Node] = []
    literal: list[str] = []
    while pos < len(text):
        char = text[pos]
        if char == "}" and in_default:
            break
        if char != "$":
            literal.append(char)
            pos += 1
        elif text.startswith("$$", pos):
            literal.append("$")
            pos += 2
        elif text.startswith("${", pos):
            if literal:
                nodes.append("".join(literal))
                literal = []
            ref, pos = _parse_ref(text, pos + 2)
            nodes.append(ref)
        else:
            raise TemplateSyntaxError(f"unescaped '$' at offset {pos}")
    else:
        if in_default:
            raise TemplateSyntaxError("unterminated '${' in default")
    if literal:
        nodes.append("".join(literal))
    return tuple(nodes), pos


def _parse_ref(text: str, pos: int) -> tuple[_Ref, int]:
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise TemplateSyntaxError(f"invalid variable name at offset {pos}")
    name, pos = match.group(), match.end()
    if text.startswith("}", pos):
        return _Ref(name, None), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse_nodes(text, pos + 2, in_default=True)
        return _Ref(name, default), pos + 1
    if pos >= len(text):
        raise TemplateSyntaxError(f"unterminated '${{{name}'")
    raise TemplateSyntaxError(f"unexpected {text[pos]!r} at offset {pos} after '${{{name}'")
