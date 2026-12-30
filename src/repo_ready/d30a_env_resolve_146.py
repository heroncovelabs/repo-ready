"""Resolve layered environment variable templates (variant d30a-146).

``resolve_env`` takes a sequence of layers, each a mapping of variable name to
template.  Layers apply in order, so a later layer replaces an earlier layer's
template for the same name.  Templates support:

- ``${NAME}``: the resolved value of ``NAME``;
- ``${NAME:-default}``: the resolved value of ``NAME``, or the literal
  ``default`` when ``NAME`` is undefined or resolves to an empty string;
- ``$$``: a literal ``$``.

Any other ``$`` is malformed, and defaults are literal text that may not
contain ``$``, ``{`` or ``}``.  References always point at the final merged
variable, so ``PATH=${PATH}`` is a cycle even if an earlier layer defined
``PATH``.  Cycles raise ``EnvCycleError``; undefined references without a
default are reported as ``MissingReference`` diagnostics (raised as
``EnvMissingError`` unless ``strict=False``).  Results are sorted by name so
the same inputs always produce an identical ``EnvResolution``.  Error messages
name variables, layers and offsets but never echo values, which may be secrets.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_REFERENCE = re.compile(r"\$\{(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^${}]*))?\}")


class EnvResolveError(ValueError):
    """Base class for every resolution failure caused by input values."""


class EnvTemplateError(EnvResolveError):
    """Raised for an invalid variable name or a malformed template."""


@dataclass(frozen=True)
class Reference:
    """A ``${NAME}`` or ``${NAME:-default}`` placeholder inside a template."""

    name: str
    default: str | None = None


@dataclass(frozen=True, order=True)
class MissingReference:
    """An undefined name referenced without a default."""

    variable: str  # variable whose template holds the reference
    reference: str  # the undefined name
    layer: int  # index of the layer that supplied the template


@dataclass(frozen=True)
class EnvResolution:
    """Resolved values, the layer each template came from, and diagnostics.

    ``values`` and ``sources`` are read-only mappings ordered by name;
    ``missing`` is sorted by variable, then reference.  Missing references
    resolve to an empty string.
    """

    values: Mapping[str, str]
    sources: Mapping[str, int]
    missing: tuple[MissingReference, ...]


class EnvCycleError(EnvResolveError):
    """Raised when variables reference each other in a loop."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("reference cycle: " + " -> ".join(cycle))


class EnvMissingError(EnvResolveError):
    """Raised in strict mode when references are undefined and have no default."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        self.missing = missing
        details = ", ".join(f"{m.variable} -> {m.reference} (layer {m.layer})" for m in missing)
        super().__init__(f"undefined references without default: {details}")


Token = str | Reference


def parse_template(template: str) -> tuple[Token, ...]:
    """Split ``template`` into literal strings and ``Reference`` placeholders.

    Adjacent literal text (including ``$$`` escapes) is merged; an empty
    template yields an empty tuple.
    """
    if not isinstance(template, str):
        raise TypeError("template must be a string")
    tokens: list[Token] = []
    literal: list[str] = []
    pos = 0
    while pos < len(template):
        dollar = template.find("$", pos)
        if dollar == -1:
            literal.append(template[pos:])
            break
        literal.append(template[pos:dollar])
        if template.startswith("$$", dollar):
            literal.append("$")
            pos = dollar + 2
            continue
        match = _REFERENCE.match(template, dollar)
        if match is None:
            raise EnvTemplateError(f"malformed reference at offset {dollar}")
        _flush(literal, tokens)
        tokens.append(Reference(match["name"], match["default"]))
        pos = match.end()
    _flush(literal, tokens)
    return tuple(tokens)


def resolve_env(layers: Sequence[Mapping[str, str]], *, strict: bool = True) -> EnvResolution:
    """Merge ``layers`` and expand every template.

    Raises ``TypeError`` for wrongly typed arguments, ``EnvTemplateError`` for
    invalid names or templates, ``EnvCycleError`` for reference loops and, when
    ``strict`` is true, ``EnvMissingError`` for undefined references.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    if not isinstance(strict, bool):
        raise TypeError("strict must be a bool")
    templates = _merge(layers)
    graph = {
        name: tuple(t.name for t in tokens if isinstance(t, Reference) and t.name in templates)
        for name, (_, tokens) in templates.items()
    }

    resolved: dict[str, str] = {}
    missing: set[MissingReference] = set()
    for name in _resolution_order(graph):
        layer, tokens = templates[name]
        parts: list[str] = []
        for token in tokens:
            if isinstance(token, str):
                parts.append(token)
                continue
            value = resolved.get(token.name, "")
            if not value and token.default is not None:
                value = token.default
            elif token.name not in templates:
                missing.add(MissingReference(name, token.name, layer))
            parts.append(value)
        resolved[name] = "".join(parts)

    diagnostics = tuple(sorted(missing))
    if strict and diagnostics:
        raise EnvMissingError(diagnostics)
    names = sorted(templates)
    return EnvResolution(
        values=MappingProxyType({name: resolved[name] for name in names}),
        sources=MappingProxyType({name: templates[name][0] for name in names}),
        missing=diagnostics,
    )


def _flush(literal: list[str], tokens: list[Token]) -> None:
    text = "".join(literal)
    if text:
        tokens.append(text)
    literal.clear()


def _merge(layers: Sequence[Mapping[str, str]]) -> dict[str, tuple[int, tuple[Token, ...]]]:
    templates: dict[str, tuple[int, tuple[Token, ...]]] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping")
        for name, template in layer.items():
            if not isinstance(name, str):
                raise TypeError(f"layer {index}: variable names must be strings")
            if _NAME.fullmatch(name) is None:
                raise EnvTemplateError(f"layer {index}: invalid variable name {name!r}")
            if not isinstance(template, str):
                raise TypeError(f"layer {index} variable {name}: template must be a string")
            try:
                tokens = parse_template(template)
            except EnvTemplateError as exc:
                raise EnvTemplateError(f"layer {index} variable {name}: {exc}") from None
            templates[name] = (index, tokens)
    return templates


def _resolution_order(graph: Mapping[str, tuple[str, ...]]) -> list[str]:
    """Order names so dependencies come first; iterative to allow deep chains."""
    order: list[str] = []
    done: set[str] = set()
    for root in sorted(graph):
        if root in done:
            continue
        path = [root]
        on_path = {root}
        pending = [iter(graph[root])]
        while pending:
            dep = next(pending[-1], None)
            if dep is None:
                pending.pop()
                finished = path.pop()
                on_path.discard(finished)
                done.add(finished)
                order.append(finished)
            elif dep in on_path:
                raise EnvCycleError(tuple(path[path.index(dep) :]) + (dep,))
            elif dep not in done:
                path.append(dep)
                on_path.add(dep)
                pending.append(iter(graph[dep]))
    return order
