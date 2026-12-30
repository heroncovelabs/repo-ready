"""Resolve layered environment variable templates (variant d30b-196).

``resolve_env`` merges a sequence of layers (mappings of variable name to
template string); later layers override earlier ones.  Every value is then
expanded as a template supporting:

- ``${NAME}``: the resolved value of ``NAME``;
- ``${NAME:-default}``: the resolved value of ``NAME``, or the literal
  ``default`` when ``NAME`` is undefined or resolves to the empty string;
- ``$$``: a literal ``$``.

Any other use of ``$`` (bare ``$NAME``, unterminated ``${``, unsupported
operators, invalid names, ``$``/``{``/``}`` inside a default) is rejected.
Self-referencing chains raise :class:`CycleError` naming the cycle, and
references to undefined variables without a default are reported as
:class:`MissingReference` diagnostics.  Output is ordered by variable name, so
results are deterministic regardless of input ordering.  Stdlib only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "CycleError",
    "EnvResolveError",
    "MissingReference",
    "MissingVariableError",
    "Reference",
    "Resolution",
    "TemplateSyntaxError",
    "merge_layers",
    "parse_template",
    "resolve_env",
]

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPRESSION = re.compile(r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^${}]*))?")


class EnvResolveError(ValueError):
    """Base class for invalid layers or templates."""


class TemplateSyntaxError(EnvResolveError):
    """A template contains a malformed ``$`` expression."""


class CycleError(EnvResolveError):
    """Variables reference each other in a loop."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("reference cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class MissingReference:
    """``key``'s template references the undefined variable ``name``."""

    key: str
    name: str


class MissingVariableError(EnvResolveError):
    """Templates reference undefined variables that have no default."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        self.missing = missing
        details = ", ".join(f"{ref.name} (referenced by {ref.key})" for ref in missing)
        super().__init__(f"undefined variables: {details}")


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` expression; ``default`` is ``None`` when absent."""

    name: str
    default: str | None = None


@dataclass(frozen=True)
class Resolution:
    """Resolved values, the layer index each key came from, and missing references."""

    values: dict[str, str]
    sources: dict[str, int]
    missing: tuple[MissingReference, ...]


def parse_template(template: str) -> tuple[str | Reference, ...]:
    """Split ``template`` into literal strings and :class:`Reference` parts."""
    if not isinstance(template, str):
        raise TypeError(f"template must be a string, got {type(template).__name__}")
    parts: list[str | Reference] = []
    literal: list[str] = []
    index = 0
    while index < len(template):
        char = template[index]
        if char != "$":
            literal.append(char)
            index += 1
            continue
        following = template[index + 1 : index + 2]
        if following == "$":
            literal.append("$")
            index += 2
            continue
        if following != "{":
            raise TemplateSyntaxError(f"bare '$' at offset {index}; use ${{NAME}} or $$")
        end = template.find("}", index + 2)
        if end == -1:
            raise TemplateSyntaxError(f"unterminated '${{' at offset {index}")
        match = _EXPRESSION.fullmatch(template, index + 2, end)
        if match is None:
            raise TemplateSyntaxError(f"malformed expression {template[index : end + 1]!r} at offset {index}")
        if literal:
            parts.append("".join(literal))
            literal = []
        parts.append(Reference(match["name"], match["default"]))
        index = end + 1
    if literal:
        parts.append("".join(literal))
    return tuple(parts)


def merge_layers(layers: list[Mapping[str, str]] | tuple[Mapping[str, str], ...]) -> tuple[dict[str, str], dict[str, int]]:
    """Merge ``layers`` (later wins) into sorted ``(values, sources)`` dicts."""
    if not isinstance(layers, (list, tuple)):
        raise TypeError(f"layers must be a list or tuple of mappings, got {type(layers).__name__}")
    merged: dict[str, str] = {}
    sources: dict[str, int] = {}
    for position, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {position} must be a mapping, got {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layer {position}: key {key!r} must be a string")
            if _NAME.fullmatch(key) is None:
                raise EnvResolveError(f"layer {position}: invalid variable name {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"layer {position}: value of {key} must be a string, got {type(value).__name__}")
            merged[key] = value
            sources[key] = position
    ordered = sorted(merged)
    return {key: merged[key] for key in ordered}, {key: sources[key] for key in ordered}


def _resolution_order(dependencies: dict[str, tuple[str, ...]]) -> list[str]:
    """Return keys so each follows its dependencies; raise :class:`CycleError` on a loop."""
    order: list[str] = []
    finished: set[str] = set()
    for root in dependencies:
        if root in finished:
            continue
        path = [root]
        on_path = {root}
        pending = [iter(dependencies[root])]
        while pending:
            child = next(pending[-1], None)
            if child is None:
                done = path.pop()
                on_path.discard(done)
                pending.pop()
                finished.add(done)
                order.append(done)
            elif child in on_path:
                raise CycleError(tuple(path[path.index(child) :]) + (child,))
            elif child not in finished:
                path.append(child)
                on_path.add(child)
                pending.append(iter(dependencies[child]))
    return order


def resolve_env(
    layers: list[Mapping[str, str]] | tuple[Mapping[str, str], ...],
    *,
    strict: bool = True,
) -> Resolution:
    """Merge ``layers`` and expand every template.

    With ``strict`` (the default) any reference to an undefined variable without
    a default raises :class:`MissingVariableError` listing all of them; otherwise
    such references expand to ``""`` and are reported in ``Resolution.missing``.
    """
    if not isinstance(strict, bool):
        raise TypeError(f"strict must be a bool, got {type(strict).__name__}")
    merged, sources = merge_layers(layers)
    parsed: dict[str, tuple[str | Reference, ...]] = {}
    for key, template in merged.items():
        try:
            parsed[key] = parse_template(template)
        except TemplateSyntaxError as error:
            raise TemplateSyntaxError(f"{key}: {error}") from None
    dependencies = {
        key: tuple(sorted({part.name for part in parts if isinstance(part, Reference) and part.name in parsed}))
        for key, parts in parsed.items()
    }
    resolved: dict[str, str] = {}
    missing: set[MissingReference] = set()
    for key in _resolution_order(dependencies):
        pieces: list[str] = []
        for part in parsed[key]:
            if isinstance(part, str):
                pieces.append(part)
                continue
            value = resolved.get(part.name)
            if not value and part.default is not None:
                value = part.default
            elif value is None:
                missing.add(MissingReference(key, part.name))
                value = ""
            pieces.append(value)
        resolved[key] = "".join(pieces)
    diagnostics = tuple(sorted(missing, key=lambda ref: (ref.key, ref.name)))
    if strict and diagnostics:
        raise MissingVariableError(diagnostics)
    return Resolution(values={key: resolved[key] for key in merged}, sources=sources, missing=diagnostics)
