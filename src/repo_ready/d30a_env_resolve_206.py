"""Resolve layered environment variable templates (variant d30a-206).

``resolve_env`` takes an ordered sequence of layers (mappings of variable name
to template), lowest priority first; a later layer overrides earlier ones.
Each final template is expanded against the merged variables:

- ``${NAME}`` is replaced by the resolved value of ``NAME``;
- ``${NAME:-default}`` uses ``default`` when ``NAME`` is undefined or resolves
  to the empty string.  The default may itself contain references and is only
  expanded when it is used;
- ``$$`` is a literal ``$``.  Any other ``$`` is malformed.

Malformed input (wrong types, invalid names, NUL characters, malformed
templates in any layer) raises ``EnvResolveError``.  Unresolvable variables
are reported instead of raised: references to undefined variables without a
default are listed in ``missing``, reference cycles in ``cycles``, and every
variable that could not be expanded (including those depending on such
variables) in ``unresolved``.  All results are sorted, so the same input
always produces an identical ``EnvResolution``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised when layers, names or templates are malformed."""


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` placeholder in a parsed template."""

    name: str
    default: tuple[Part, ...] | None = None


Part = str | Reference


@dataclass(frozen=True)
class MissingReference:
    """``variable`` references ``name``, which is undefined and has no default."""

    variable: str
    name: str


@dataclass(frozen=True)
class EnvResolution:
    """Outcome of ``resolve_env``; every tuple is sorted."""

    values: tuple[tuple[str, str], ...]
    missing: tuple[MissingReference, ...]
    cycles: tuple[tuple[str, ...], ...]
    unresolved: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.unresolved

    def as_dict(self) -> dict[str, str]:
        return dict(self.values)


class _Unresolved(Exception):
    """Internal signal that a variable could not be expanded."""


def parse_template(template: str) -> tuple[Part, ...]:
    """Split ``template`` into literal text and ``Reference`` parts."""
    if not isinstance(template, str):
        raise EnvResolveError(f"template must be a str, got {type(template).__name__}")
    if "\x00" in template:
        raise EnvResolveError("template must not contain NUL characters")
    try:
        parts, _ = _parse_parts(template, 0, nested=False)
    except RecursionError:
        raise EnvResolveError("template defaults are nested too deeply") from None
    return parts


def _parse_parts(text: str, pos: int, *, nested: bool) -> tuple[tuple[Part, ...], int]:
    parts: list[Part] = []
    literal: list[str] = []
    while pos < len(text):
        char = text[pos]
        if nested and char == "}":
            break
        if char != "$":
            literal.append(char)
            pos += 1
            continue
        following = text[pos + 1 : pos + 2]
        if following == "$":
            literal.append("$")
            pos += 2
            continue
        if following != "{":
            raise EnvResolveError(f"unescaped '$' at offset {pos}; use '$$' for a literal '$'")
        if literal:
            parts.append("".join(literal))
            literal = []
        reference, pos = _parse_reference(text, pos)
        parts.append(reference)
    else:
        if nested:
            raise EnvResolveError("unterminated '${' in template")
    if literal:
        parts.append("".join(literal))
    return tuple(parts), pos


def _parse_reference(text: str, pos: int) -> tuple[Reference, int]:
    start = pos + 2
    match = _NAME_RE.match(text, start)
    if match is None:
        raise EnvResolveError(f"invalid variable name in reference at offset {pos}")
    name = match.group()
    pos = match.end()
    if text.startswith("}", pos):
        return Reference(name), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse_parts(text, pos + 2, nested=True)
        return Reference(name, default), pos + 1
    if pos >= len(text):
        raise EnvResolveError("unterminated '${' in template")
    raise EnvResolveError(f"expected '}}' or ':-' after '${{{name}' at offset {pos}")


def _merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, tuple[Part, ...]]:
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, tuple[Part, ...]] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for name, template in layer.items():
            if not isinstance(name, str) or _NAME_RE.fullmatch(name) is None:
                raise EnvResolveError(f"layer {index} has invalid variable name {name!r}")
            try:
                merged[name] = parse_template(template)
            except EnvResolveError as exc:
                raise EnvResolveError(f"layer {index} variable {name}: {exc}") from None
    return merged


def resolve_env(layers: Sequence[Mapping[str, str]]) -> EnvResolution:
    """Merge ``layers`` (later wins) and expand every variable's template."""
    templates = _merge_layers(layers)
    resolved: dict[str, str] = {}
    failed: set[str] = set()
    missing: set[MissingReference] = set()
    cycles: set[tuple[str, ...]] = set()
    stack: list[str] = []

    def resolve_name(name: str) -> str:
        if name in resolved:
            return resolved[name]
        if name in failed:
            raise _Unresolved
        if name in stack:
            cycle = stack[stack.index(name) :]
            first = cycle.index(min(cycle))
            cycles.add(tuple(cycle[first:] + cycle[:first]))
            raise _Unresolved
        stack.append(name)
        try:
            value = expand(name, templates[name])
        except _Unresolved:
            failed.add(name)
            raise
        finally:
            stack.pop()
        resolved[name] = value
        return value

    def expand(variable: str, parts: tuple[Part, ...]) -> str:
        pieces: list[str] = []
        complete = True
        for part in parts:
            try:
                pieces.append(part if isinstance(part, str) else substitute(variable, part))
            except _Unresolved:
                complete = False
        if not complete:
            raise _Unresolved
        return "".join(pieces)

    def substitute(variable: str, reference: Reference) -> str:
        defined = reference.name in templates
        value = resolve_name(reference.name) if defined else ""
        if value:
            return value
        if reference.default is not None:
            return expand(variable, reference.default)
        if defined:
            return value
        missing.add(MissingReference(variable, reference.name))
        raise _Unresolved

    for name in sorted(templates):
        try:
            resolve_name(name)
        except _Unresolved:
            pass
        except RecursionError:
            raise EnvResolveError("variable references are nested too deeply") from None

    return EnvResolution(
        values=tuple(sorted(resolved.items())),
        missing=tuple(sorted(missing, key=lambda m: (m.variable, m.name))),
        cycles=tuple(sorted(cycles)),
        unresolved=tuple(sorted(failed)),
    )
