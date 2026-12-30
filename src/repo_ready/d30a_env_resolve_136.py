"""Resolve layered environment variable templates (variant d30a-136).

``resolve_env`` merges a sequence of layers (later layers override earlier
ones) and expands every value as a template.  The template syntax is:

- ``${NAME}`` expands to the resolved value of ``NAME``;
- ``${NAME:-default}`` expands to ``default`` when ``NAME`` is unset or resolves
  to the empty string (shell semantics).  ``default`` is itself a template and
  is only evaluated when it is used;
- ``$$`` is a literal ``$``.  Any other ``$`` is rejected.

References to names absent from every layer and without a default expand to
the empty string and are reported as :class:`MissingKey` diagnostics.  A
reference cycle raises :class:`EnvCycleError` naming the full cycle.  Output is
deterministic: values and diagnostics are sorted.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

MAX_REFERENCE_DEPTH = 64
MAX_DEFAULT_NESTING = 8

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for invalid layers, keys or values."""


class EnvTemplateError(EnvResolveError):
    """Raised when a template is malformed."""


class EnvCycleError(EnvResolveError):
    """Raised when variables reference each other in a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("reference cycle: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True)
class Literal:
    """Literal text inside a template."""

    text: str


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference."""

    name: str
    default: tuple[Literal | Reference, ...] | None = None


Template = tuple["Literal | Reference", ...]


@dataclass(frozen=True, order=True)
class MissingKey:
    """``name`` was referenced by ``referenced_by`` but is defined nowhere."""

    name: str
    referenced_by: str


@dataclass(frozen=True)
class EnvResolution:
    """Sorted result of :func:`resolve_env`."""

    values: dict[str, str]
    missing: tuple[MissingKey, ...]

    @property
    def ok(self) -> bool:
        return not self.missing


def parse_template(text: str) -> Template:
    """Parse ``text`` into literal and reference parts."""
    if not isinstance(text, str):
        raise EnvResolveError(f"template must be a string, got {type(text).__name__}")
    parts, _ = _parse(text, 0, 0)
    return parts


def _parse(text: str, pos: int, nesting: int) -> tuple[Template, int]:
    parts: list[Literal | Reference] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            parts.append(Literal("".join(buf)))
            buf.clear()

    while pos < len(text):
        char = text[pos]
        if char == "}" and nesting:
            flush()
            return tuple(parts), pos + 1
        if char != "$":
            buf.append(char)
            pos += 1
            continue
        follower = text[pos + 1 : pos + 2]
        if follower == "$":
            buf.append("$")
            pos += 2
            continue
        if follower != "{":
            raise EnvTemplateError(f"unescaped '$' at offset {pos}; use '$$' for a literal '$'")
        match = _NAME_RE.match(text, pos + 2)
        if match is None:
            raise EnvTemplateError(f"invalid variable name at offset {pos + 2}")
        end = match.end()
        if text.startswith("}", end):
            flush()
            parts.append(Reference(match.group()))
            pos = end + 1
        elif text.startswith(":-", end):
            if nesting >= MAX_DEFAULT_NESTING:
                raise EnvTemplateError(f"defaults nested deeper than {MAX_DEFAULT_NESTING} levels")
            flush()
            default, pos = _parse(text, end + 2, nesting + 1)
            parts.append(Reference(match.group(), default))
        else:
            raise EnvTemplateError(f"expected '}}' or ':-' at offset {end}")
    if nesting:
        raise EnvTemplateError("unterminated '${'")
    flush()
    return tuple(parts), pos


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Validate ``layers`` and merge them; later layers win.  Keys are sorted."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str) or not _NAME_RE.fullmatch(key):
                raise EnvResolveError(f"layer {index}: invalid variable name {key!r}")
            if not isinstance(value, str):
                raise EnvResolveError(f"layer {index}: value of {key} must be a string")
            if "\x00" in value:
                raise EnvResolveError(f"layer {index}: value of {key} contains a NUL character")
            merged[key] = value
    return dict(sorted(merged.items()))


def resolve_env(layers: Sequence[Mapping[str, str]]) -> EnvResolution:
    """Merge ``layers`` and expand every value; see the module docstring."""
    merged = merge_layers(layers)
    templates: dict[str, Template] = {}
    for key, value in merged.items():
        try:
            templates[key] = parse_template(value)
        except EnvTemplateError as exc:
            raise EnvTemplateError(f"{key}: {exc}") from exc

    resolved: dict[str, str] = {}
    missing: set[MissingKey] = set()
    stack: list[str] = []

    def resolve_name(name: str) -> str:
        if name in resolved:
            return resolved[name]
        if name in stack:
            raise EnvCycleError(tuple(stack[stack.index(name) :]) + (name,))
        if len(stack) >= MAX_REFERENCE_DEPTH:
            raise EnvResolveError(f"reference chain deeper than {MAX_REFERENCE_DEPTH} at {name}")
        stack.append(name)
        value = render(templates[name])
        stack.pop()
        resolved[name] = value
        return value

    def render(parts: Template) -> str:
        out: list[str] = []
        for part in parts:
            if isinstance(part, Literal):
                out.append(part.text)
                continue
            value = resolve_name(part.name) if part.name in templates else ""
            if value:
                out.append(value)
            elif part.default is not None:
                out.append(render(part.default))
            elif part.name not in templates:
                missing.add(MissingKey(part.name, stack[-1]))
        return "".join(out)

    for key in templates:
        resolve_name(key)
    return EnvResolution(values=dict(sorted(resolved.items())), missing=tuple(sorted(missing)))
