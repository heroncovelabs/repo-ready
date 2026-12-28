"""Resolve layered environment variable templates (variant d28f-196).

Layers are mappings of variable names to template strings. They are merged in
order, so a later layer overrides an earlier one. Templates support:

- ``${NAME}``: the resolved value of ``NAME``;
- ``${NAME:-default}``: the value of ``NAME``, or ``default`` when ``NAME`` is
  undefined or resolves to an empty string. ``default`` is itself a template
  and may contain nested references;
- ``$$``: a literal ``$``.

A ``$`` not followed by ``{`` or ``$`` is kept literally. Malformed input
raises :class:`EnvResolveError`. Unresolvable variables never raise: they are
reported through deterministic missing-key and cycle diagnostics instead.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "EnvResolveError",
    "MissingKey",
    "Reference",
    "Resolution",
    "parse_template",
    "resolve_layers",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for malformed layers or templates."""


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference inside a template."""

    name: str
    default: tuple[str | Reference, ...] | None = None


Template = tuple[str | Reference, ...]


@dataclass(frozen=True)
class MissingKey:
    """``name`` is undefined but ``referenced_by`` needs it without a default."""

    name: str
    referenced_by: str


@dataclass(frozen=True)
class Resolution:
    """Outcome of :func:`resolve_layers`; every collection is sorted."""

    values: dict[str, str]
    missing: tuple[MissingKey, ...]
    cycles: tuple[tuple[str, ...], ...]
    unresolved: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.unresolved


def parse_template(text: str) -> Template:
    """Parse ``text`` into literal strings and :class:`Reference` nodes."""
    if not isinstance(text, str):
        raise EnvResolveError(f"template must be a string, got {type(text).__name__}")
    nodes, pos = _parse(text, 0, in_default=False)
    assert pos == len(text)
    return nodes


def _parse(text: str, pos: int, *, in_default: bool) -> tuple[Template, int]:
    """Parse from ``pos`` until the end (or the closing ``}`` of a default)."""
    nodes: list[str | Reference] = []
    literal: list[str] = []
    while pos < len(text):
        char = text[pos]
        if in_default and char == "}":
            break
        if text.startswith("$$", pos):
            literal.append("$")
            pos += 2
        elif text.startswith("${", pos):
            if literal:
                nodes.append("".join(literal))
                literal = []
            reference, pos = _parse_reference(text, pos + 2)
            nodes.append(reference)
        else:
            literal.append(char)
            pos += 1
    if literal:
        nodes.append("".join(literal))
    return tuple(nodes), pos


def _parse_reference(text: str, pos: int) -> tuple[Reference, int]:
    """Parse a reference body starting just after ``${``."""
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise EnvResolveError(f"invalid variable name at offset {pos} in {text!r}")
    name = match.group()
    pos = match.end()
    if text.startswith("}", pos):
        return Reference(name), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse(text, pos + 2, in_default=True)
        if pos < len(text):
            return Reference(name, default), pos + 1
    elif pos < len(text):
        raise EnvResolveError(f"unexpected {text[pos]!r} at offset {pos} in {text!r}")
    raise EnvResolveError(f"unterminated reference to {name!r} in {text!r}")


def _merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, Template]:
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, Template] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str) or _NAME_RE.fullmatch(key) is None:
                raise EnvResolveError(f"layer {index} has invalid variable name {key!r}")
            if not isinstance(value, str):
                raise EnvResolveError(
                    f"layer {index} value for {key!r} must be a string, got {type(value).__name__}"
                )
            try:
                merged[key] = parse_template(value)
            except EnvResolveError as error:
                raise EnvResolveError(f"layer {index} variable {key!r}: {error}") from None
    return merged


def resolve_layers(layers: Sequence[Mapping[str, str]]) -> Resolution:
    """Merge ``layers`` (later wins) and resolve every variable's template."""
    templates = _merge_layers(layers)
    resolved: dict[str, str | None] = {}
    stack: list[str] = []
    missing: set[MissingKey] = set()
    cycles: set[tuple[str, ...]] = set()

    def resolve_name(name: str) -> str | None:
        if name in resolved:
            return resolved[name]
        if name in stack:
            cycle = stack[stack.index(name) :]
            start = cycle.index(min(cycle))
            cycles.add(tuple(cycle[start:] + cycle[:start]))
            return None
        stack.append(name)
        value = expand(templates[name], name)
        stack.pop()
        resolved[name] = value
        return value

    def expand(template: Template, owner: str) -> str | None:
        # Keep going after a failure so every diagnostic is collected.
        parts: list[str] = []
        failed = False
        for node in template:
            value = node if isinstance(node, str) else expand_reference(node, owner)
            if value is None:
                failed = True
            else:
                parts.append(value)
        return None if failed else "".join(parts)

    def expand_reference(reference: Reference, owner: str) -> str | None:
        if reference.name in templates:
            value = resolve_name(reference.name)
            if value is None or value or reference.default is None:
                return value
        elif reference.default is None:
            missing.add(MissingKey(reference.name, owner))
            return None
        return expand(reference.default, owner)

    for name in sorted(templates):
        resolve_name(name)

    return Resolution(
        values={name: value for name, value in sorted(resolved.items()) if value is not None},
        missing=tuple(sorted(missing, key=lambda item: (item.name, item.referenced_by))),
        cycles=tuple(sorted(cycles)),
        unresolved=tuple(sorted(name for name, value in resolved.items() if value is None)),
    )
