"""Resolve layered environment variable templates (variant d28f-036).

Layers are mappings of variable names to template strings.  Later layers
override earlier ones, then every value is expanded against the merged map.

Template syntax:

* ``${NAME}`` -- the resolved value of ``NAME``.
* ``${NAME:-default}`` -- ``NAME`` if it is defined and non-empty, otherwise
  ``default``.  The default may itself contain templates and is only expanded
  when it is used.
* ``$$`` -- a literal ``$``.  Any other ``$`` not followed by ``{`` is literal.

Reference cycles raise :class:`EnvCycleError`.  References to undefined names
without a default raise :class:`EnvMissingError` (or are reported and expanded
to an empty string when ``strict=False``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "EnvCycleError",
    "EnvMissingError",
    "EnvResolveError",
    "EnvTemplateError",
    "MissingReference",
    "Resolution",
    "merge_layers",
    "resolve_env",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base error for invalid input or failed resolution."""


class EnvTemplateError(EnvResolveError):
    """A template string is malformed."""


class EnvCycleError(EnvResolveError):
    """Variables reference each other in a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("reference cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class MissingReference:
    """An undefined variable and the sorted names of the variables using it."""

    name: str
    referenced_by: tuple[str, ...]


class EnvMissingError(EnvResolveError):
    """One or more referenced variables are undefined and have no default."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        self.missing = missing
        details = "; ".join(
            f"{ref.name} (referenced by {', '.join(ref.referenced_by)})" for ref in missing
        )
        super().__init__(f"missing variables: {details}")


@dataclass(frozen=True)
class Resolution:
    """Resolved values (sorted by name) and any unresolved references."""

    values: dict[str, str]
    missing: tuple[MissingReference, ...] = ()


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Token, ...] | None


_Token = Union[str, _Ref]


def _validate_name(name: object, where: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise EnvResolveError(f"invalid variable name {name!r} in {where}")
    return name


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Merge ``layers`` so later layers win; return a dict sorted by name."""
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for name, value in layer.items():
            _validate_name(name, f"layer {index}")
            if not isinstance(value, str):
                raise EnvResolveError(
                    f"value of {name!r} in layer {index} must be a string, "
                    f"got {type(value).__name__}"
                )
            merged[name] = value
    return dict(sorted(merged.items()))


def _parse(template: str, pos: int, owner: str, in_default: bool) -> tuple[tuple[_Token, ...], int]:
    """Parse from ``pos``; inside a default, stop at the closing ``}``."""
    tokens: list[_Token] = []
    literal: list[str] = []
    length = len(template)
    while pos < length:
        char = template[pos]
        if in_default and char == "}":
            break
        if char == "$" and template.startswith("$$", pos):
            literal.append("$")
            pos += 2
        elif char == "$" and template.startswith("${", pos):
            if literal:
                tokens.append("".join(literal))
                literal = []
            ref, pos = _parse_ref(template, pos + 2, owner)
            tokens.append(ref)
        else:
            literal.append(char)
            pos += 1
    if in_default and pos >= length:
        raise EnvTemplateError(f"unterminated '${{' in value of {owner!r}")
    if literal:
        tokens.append("".join(literal))
    return tuple(tokens), pos


def _parse_ref(template: str, pos: int, owner: str) -> tuple[_Ref, int]:
    match = _NAME_RE.match(template, pos)
    if match is None:
        raise EnvTemplateError(f"invalid reference at offset {pos - 2} in value of {owner!r}")
    name = match.group()
    pos = match.end()
    if template.startswith("}", pos):
        return _Ref(name, None), pos + 1
    if template.startswith(":-", pos):
        default, pos = _parse(template, pos + 2, owner, in_default=True)
        return _Ref(name, default), pos + 1
    if pos >= len(template):
        raise EnvTemplateError(f"unterminated '${{' in value of {owner!r}")
    raise EnvTemplateError(
        f"unexpected {template[pos]!r} after {name!r} in value of {owner!r}"
    )


def resolve_env(layers: Sequence[Mapping[str, str]], *, strict: bool = True) -> Resolution:
    """Merge ``layers`` and expand every template.

    Raises :class:`EnvResolveError` for malformed input, :class:`EnvCycleError`
    for reference cycles and, when ``strict`` is true, :class:`EnvMissingError`
    for undefined references without a default.
    """
    merged = merge_layers(layers)
    parsed = {name: _parse(value, 0, name, in_default=False)[0] for name, value in merged.items()}
    resolved: dict[str, str] = {}
    missing: dict[str, set[str]] = {}
    stack: list[str] = []

    def expand(tokens: tuple[_Token, ...], owner: str) -> str:
        parts: list[str] = []
        for token in tokens:
            if isinstance(token, str):
                parts.append(token)
                continue
            value = resolve(token.name) if token.name in parsed else None
            if token.default is not None and not value:
                value = expand(token.default, owner)
            elif value is None:
                missing.setdefault(token.name, set()).add(owner)
                value = ""
            parts.append(value)
        return "".join(parts)

    def resolve(name: str) -> str:
        if name in resolved:
            return resolved[name]
        if name in stack:
            raise EnvCycleError(tuple(stack[stack.index(name):]) + (name,))
        stack.append(name)
        resolved[name] = expand(parsed[name], name)
        stack.pop()
        return resolved[name]

    for name in parsed:
        resolve(name)

    report = tuple(
        MissingReference(name, tuple(sorted(owners))) for name, owners in sorted(missing.items())
    )
    if strict and report:
        raise EnvMissingError(report)
    return Resolution(values={name: resolved[name] for name in parsed}, missing=report)
