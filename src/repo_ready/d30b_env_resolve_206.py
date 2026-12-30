"""Resolve layered environment variable templates (variant d30b-206).

``resolve_env`` merges a sequence of layers (later layers override earlier
ones) and expands every value against the merged result.  Values may contain:

- ``${NAME}``: the resolved value of ``NAME``;
- ``${NAME:-default}``: the resolved value of ``NAME``, or the literal
  ``default`` when ``NAME`` is undefined or resolves to an empty string;
- ``$$``: a literal ``$``.

Any other use of ``$`` is malformed.  Defaults are literal text and may not
contain ``$``, ``{`` or ``}``.  Names must match ``[A-Za-z_][A-Za-z0-9_]*``.

References to undefined names without a default expand to an empty string
and are reported in ``Resolution.missing``.  Reference cycles raise
``EnvCycleError``.  Keys are visited in sorted order and references in textual
order, so the same input always gives the same result or the same error.
Error messages name keys and layers but never echo values, which may be
secrets.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BRACED_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^${}]*))?\}")


class EnvResolveError(ValueError):
    """Base class for invalid layers, malformed templates and cycles."""


class EnvTemplateError(EnvResolveError):
    """Raised when a value contains a malformed ``$`` expression."""


class EnvCycleError(EnvResolveError):
    """Raised when variables reference each other in a loop."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("reference cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True)
class Reference:
    """One ``${NAME}`` or ``${NAME:-default}`` occurrence in a template."""

    name: str
    default: str | None = None


@dataclass(frozen=True, order=True)
class MissingReference:
    """An undefined variable ``name`` referenced, without default, by ``referenced_by``."""

    name: str
    referenced_by: str


@dataclass(frozen=True)
class Resolution:
    """Fully expanded values (sorted by key) plus missing-key diagnostics."""

    values: Mapping[str, str]
    missing: tuple[MissingReference, ...]

    @property
    def ok(self) -> bool:
        return not self.missing


Segment = str | Reference


def parse_template(text: str, key: str = "<template>") -> tuple[Segment, ...]:
    """Split ``text`` into literal strings and ``Reference`` objects.

    ``key`` only labels error messages.
    """
    if not isinstance(text, str):
        raise EnvTemplateError(f"{key}: template must be a string")
    segments: list[Segment] = []
    literal = ""
    pos = 0
    while (dollar := text.find("$", pos)) != -1:
        literal += text[pos:dollar]
        if text.startswith("$$", dollar):
            literal += "$"
            pos = dollar + 2
            continue
        match = _BRACED_RE.match(text, dollar + 1)
        if match is None:
            raise EnvTemplateError(f"{key}: malformed expression at offset {dollar}")
        if literal:
            segments.append(literal)
            literal = ""
        segments.append(Reference(match.group(1), match.group(2)))
        pos = match.end()
    literal += text[pos:]
    if literal:
        segments.append(literal)
    return tuple(segments)


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Validate ``layers`` and merge them; later layers win.  Keys are sorted."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index}: must be a mapping")
        for key, value in layer.items():
            if not isinstance(key, str) or _NAME_RE.fullmatch(key) is None:
                raise EnvResolveError(f"layer {index}: invalid variable name {key!r}")
            if not isinstance(value, str):
                raise EnvResolveError(f"layer {index}: value of {key} must be a string")
            merged[key] = value
    return dict(sorted(merged.items()))


def resolve_env(layers: Sequence[Mapping[str, str]]) -> Resolution:
    """Merge ``layers`` and expand every template; see the module docstring."""
    merged = merge_layers(layers)
    templates = {key: parse_template(value, key) for key, value in merged.items()}
    resolved: dict[str, str] = {}
    missing: set[MissingReference] = set()
    for root in templates:
        if root in resolved:
            continue
        # Iterative depth-first walk so long reference chains cannot hit the
        # recursion limit.  Each frame is (key, next segment index, parts).
        stack: list[tuple[str, int, list[str]]] = [(root, 0, [])]
        active = {root}
        while stack:
            key, index, parts = stack[-1]
            segments = templates[key]
            if index == len(segments):
                stack.pop()
                active.discard(key)
                resolved[key] = "".join(parts)
                continue
            segment = segments[index]
            if isinstance(segment, str):
                parts.append(segment)
            elif segment.name in templates and segment.name not in resolved:
                if segment.name in active:
                    names = [frame[0] for frame in stack]
                    raise EnvCycleError(tuple(names[names.index(segment.name) :]) + (segment.name,))
                stack.append((segment.name, 0, []))
                active.add(segment.name)
                continue  # revisit this segment once the reference is resolved
            else:
                value = resolved.get(segment.name, "")
                if segment.name not in templates and segment.default is None:
                    missing.add(MissingReference(segment.name, key))
                if not value and segment.default is not None:
                    value = segment.default
                parts.append(value)
            stack[-1] = (key, index + 1, parts)
    return Resolution(
        values=MappingProxyType({key: resolved[key] for key in templates}),
        missing=tuple(sorted(missing)),
    )
