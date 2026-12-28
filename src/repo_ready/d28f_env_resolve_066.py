"""Resolve layered environment variable templates such as ``${VAR:-default}``.

``resolve_env_template`` expands ``${NAME}`` and ``${NAME:-default}`` references
in a template string against an ordered sequence of environment layers.

Semantics:

- Layers are ordered by priority: the first layer that defines a name wins.
- ``${NAME}`` requires the name to resolve; a missing name raises
  :class:`EnvMissingKeyError` carrying the reference chain for diagnostics.
- ``${NAME:-default}`` falls back to ``default`` when the name is undefined or
  resolves to the empty string (shell ``:-`` semantics). The default is itself
  a template and is only expanded when it is actually used.
- Values are templates too, so layered values may reference other names. A
  name that is re-entered while its own value is being expanded raises
  :class:`EnvCycleError` with the full cycle.
- Expansion depth is bounded by ``max_depth``; deeper chains raise
  :class:`EnvResolveError`.
- A ``$`` that is not followed by ``{`` is literal text.

Every layer and every record is validated before any lookup, so malformed input
is reported even when it would not influence the result. The module uses only
the standard library and never reads the process environment.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "EnvCycleError",
    "EnvMissingKeyError",
    "EnvResolution",
    "EnvResolveError",
    "EnvTemplateError",
    "resolve_env_template",
]

DEFAULT_MAX_DEPTH = 32

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_OPEN = "${"
_DEFAULT_SEP = ":-"


class EnvResolveError(ValueError):
    """Base class for every error raised while resolving a template."""


class EnvTemplateError(EnvResolveError):
    """A template or environment record is malformed.

    ``position`` is the offset of the offending text in the string where it was
    found, or ``None`` when the problem is in an environment record.
    """

    def __init__(self, message: str, position: int | None = None) -> None:
        super().__init__(message)
        self.position = position


class EnvMissingKeyError(EnvResolveError):
    """A required name is defined in no layer.

    ``key`` is the missing name and ``chain`` the names being expanded when it
    was referenced, outermost first.
    """

    def __init__(self, key: str, chain: tuple[str, ...]) -> None:
        self.key = key
        self.chain = chain
        path = " -> ".join(chain) if chain else "<template>"
        super().__init__(f"missing environment key {key!r} (reference chain: {path})")


class EnvCycleError(EnvResolveError):
    """A name refers back to itself while its value is being expanded.

    ``cycle`` lists the names of the cycle, starting and ending with the
    repeated name, for example ``("A", "B", "A")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("environment reference cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class EnvResolution:
    """Result of :func:`resolve_env_template`.

    ``value`` is the fully expanded text. ``referenced`` holds every name whose
    value or default was consulted and ``defaulted`` the names whose default was
    used. Both are sorted and de-duplicated.
    """

    value: str
    referenced: tuple[str, ...]
    defaulted: tuple[str, ...]


def _validate_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layer {index} has a non-string key: {key!r}")
            if _NAME_RE.fullmatch(key) is None:
                raise EnvTemplateError(f"layer {index} has an invalid name: {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"layer {index} value for {key!r} must be a string")
        checked.append(layer)
    return tuple(checked)


def _find_close(text: str, start: int) -> int:
    """Return the index of the ``}`` closing a default that begins at ``start``.

    Nested ``${...}`` references inside the default are skipped. Returns -1 when
    the default is never closed.
    """
    depth = 0
    i = start
    while i < len(text):
        if text.startswith(_OPEN, i):
            depth += 1
            i += 2
            continue
        if text[i] == "}":
            if depth == 0:
                return i
            depth -= 1
        i += 1
    return -1


class _Resolver:
    def __init__(self, layers: tuple[Mapping[str, str], ...], max_depth: int) -> None:
        self._layers = layers
        self._max_depth = max_depth
        self.referenced: set[str] = set()
        self.defaulted: set[str] = set()

    def expand(self, text: str, stack: tuple[str, ...]) -> str:
        out: list[str] = []
        pos = 0
        while True:
            start = text.find(_OPEN, pos)
            if start == -1:
                out.append(text[pos:])
                return "".join(out)
            out.append(text[pos:start])
            name, default, end = _parse_reference(text, start)
            out.append(self._lookup(name, default, stack))
            pos = end

    def _lookup(self, name: str, default: str | None, stack: tuple[str, ...]) -> str:
        self.referenced.add(name)
        if name in stack:
            cycle = stack[stack.index(name) :] + (name,)
            raise EnvCycleError(cycle)
        if len(stack) + 1 > self._max_depth:
            raise EnvResolveError(
                f"reference depth exceeds max_depth={self._max_depth} at {name!r}"
            )
        value = self._defined_value(name)
        if value is not None and (value != "" or default is None):
            return self.expand(value, stack + (name,))
        if default is not None:
            self.defaulted.add(name)
            return self.expand(default, stack)
        raise EnvMissingKeyError(name, stack)

    def _defined_value(self, name: str) -> str | None:
        for layer in self._layers:
            if name in layer:
                return layer[name]
        return None


def _parse_reference(text: str, start: int) -> tuple[str, str | None, int]:
    """Parse the reference opening at ``start``.

    Returns ``(name, default, end)`` where ``end`` is the offset just past the
    closing brace and ``default`` is ``None`` when no ``:-`` clause is present.
    """
    name_start = start + len(_OPEN)
    match = _NAME_RE.match(text, name_start)
    if match is None:
        raise EnvTemplateError(f"invalid reference name at offset {name_start}", start)
    name = match.group(0)
    after = match.end()
    if text.startswith("}", after):
        return name, None, after + 1
    if text.startswith(_DEFAULT_SEP, after):
        body_start = after + len(_DEFAULT_SEP)
        close = _find_close(text, body_start)
        if close == -1:
            raise EnvTemplateError(f"unterminated reference {name!r}", start)
        return name, text[body_start:close], close + 1
    raise EnvTemplateError(f"malformed reference {name!r} at offset {start}", start)


def resolve_env_template(
    template: str,
    layers: Sequence[Mapping[str, str]],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> EnvResolution:
    """Expand ``${NAME}`` and ``${NAME:-default}`` references in ``template``.

    ``layers`` is ordered by priority (first wins). Raises :class:`TypeError` for
    wrong argument types, :class:`EnvTemplateError` for malformed templates or
    records, :class:`EnvMissingKeyError` for unresolvable required names,
    :class:`EnvCycleError` for reference cycles and :class:`EnvResolveError` when
    ``max_depth`` is exceeded.
    """
    if not isinstance(template, str):
        raise TypeError("template must be a string")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError("max_depth must be an int")
    if max_depth < 1:
        raise ValueError("max_depth must be at least 1")
    checked = _validate_layers(layers)
    resolver = _Resolver(checked, max_depth)
    value = resolver.expand(template, ())
    return EnvResolution(
        value=value,
        referenced=tuple(sorted(resolver.referenced)),
        defaulted=tuple(sorted(resolver.defaulted)),
    )
