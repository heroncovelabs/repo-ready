"""Resolve layered environment-variable templates of the form ``${VAR}`` and
``${VAR:-default}``.

Layers are ordered mappings of variable names to raw string values.  When a
name appears in several layers the first layer (lowest index) wins.  A value
is itself a template, so it may reference other variables; every reference
is looked up in the merged view of all layers.

Semantics:

- ``${NAME}`` yields the resolved value of ``NAME``.  If ``NAME`` is absent
  from every layer the reference is a missing key and raises
  ``MissingVariableError`` (or is reported by ``missing_keys``).
- ``${NAME:-DEFAULT}`` yields the resolved value of ``NAME`` when it is present
  and non-empty; otherwise it yields the resolved ``DEFAULT``.  ``DEFAULT`` may
  itself contain references.
- ``$`` not followed by ``{`` and any ``}`` outside a reference are literal.
- A reference that leads back to a variable already being expanded raises
  ``CyclicReferenceError`` naming the full chain.
- Nesting deeper than ``max_depth`` raises ``EnvResolveError``.

Malformed templates, invalid variable names, and invalid layer records raise
``EnvResolveError``; arguments of the wrong Python type raise ``TypeError``.
Every layer record is validated, including records shadowed by an earlier
layer, so a bad record never goes unnoticed.  Results are deterministic:
``resolve_all`` and ``missing_keys`` return name-sorted tuples.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "CyclicReferenceError",
    "EnvResolveError",
    "Literal",
    "MissingVariableError",
    "Part",
    "Reference",
    "ResolvedEnv",
    "missing_keys",
    "parse_template",
    "resolve_all",
    "resolve_template",
]

DEFAULT_MAX_DEPTH = 64

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Malformed template, invalid variable name, invalid layer, or depth overflow."""


class MissingVariableError(EnvResolveError):
    """A referenced variable is absent from every layer and has no default.

    ``name`` is the missing variable; ``path`` is the chain of variables being
    expanded when it was referenced (empty for a top-level reference).
    """

    def __init__(self, name: str, path: tuple[str, ...]) -> None:
        self.name = name
        self.path = path
        via = f" (referenced via {' -> '.join(path)})" if path else ""
        super().__init__(f"missing variable {name!r}{via}")


class CyclicReferenceError(EnvResolveError):
    """A variable references itself directly or through other variables.

    ``cycle`` is the chain of names from the first occurrence of the repeated
    variable back to itself, e.g. ``("A", "B", "A")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__(f"cyclic reference: {' -> '.join(cycle)}")


@dataclass(frozen=True)
class Literal:
    """Verbatim text in a template."""

    text: str


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when no ``:-`` clause was given, otherwise the parsed
    default (possibly empty).
    """

    name: str
    default: tuple[Part, ...] | None = None


Part = Literal | Reference


@dataclass(frozen=True)
class ResolvedEnv:
    """Fully resolved variables, sorted by name."""

    values: tuple[tuple[str, str], ...]

    def as_dict(self) -> dict[str, str]:
        return dict(self.values)


def _check_name(name: str, where: str) -> None:
    if _NAME_RE.fullmatch(name) is None:
        raise EnvResolveError(f"invalid variable name in {where}: {name!r}")


def _check_max_depth(max_depth: int) -> None:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError("max_depth must be an int")
    if max_depth < 1:
        raise EnvResolveError(f"max_depth must be >= 1, got {max_depth}")


def _parse_parts(text: str, pos: int, nested: bool) -> tuple[tuple[Part, ...], int]:
    parts: list[Part] = []
    buf: list[str] = []
    while pos < len(text):
        if nested and text[pos] == "}":
            break
        if text.startswith("${", pos):
            if buf:
                parts.append(Literal("".join(buf)))
                buf = []
            reference, pos = _parse_reference(text, pos)
            parts.append(reference)
        else:
            buf.append(text[pos])
            pos += 1
    if buf:
        parts.append(Literal("".join(buf)))
    return tuple(parts), pos


def _parse_reference(text: str, pos: int) -> tuple[Reference, int]:
    start = pos
    pos += 2  # skip "${"
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise EnvResolveError(f"invalid variable name at offset {pos}")
    name = match.group(0)
    pos = match.end()
    if pos >= len(text):
        raise EnvResolveError(f"unterminated reference at offset {start}")
    if text[pos] == "}":
        return Reference(name), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse_parts(text, pos + 2, nested=True)
        if pos >= len(text):
            raise EnvResolveError(f"unterminated default for {name!r} at offset {start}")
        return Reference(name, default), pos + 1
    raise EnvResolveError(f"expected '}}' or ':-' after {name!r} at offset {pos}")


def parse_template(template: str) -> tuple[Part, ...]:
    """Parse a template into literal and reference parts.

    Raises ``TypeError`` if ``template`` is not a ``str`` and ``EnvResolveError``
    if it contains an unterminated reference or an invalid variable name.
    """
    if not isinstance(template, str):
        raise TypeError("template must be a str")
    parts, _ = _parse_parts(template, 0, nested=False)
    return parts


def _validate_layers(layers: object) -> dict[str, str]:
    """Validate every record of every layer and return the merged view."""
    if not isinstance(layers, (list, tuple)):
        raise TypeError("layers must be a list or tuple of mappings")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layer {index} has a non-str key")
            if not isinstance(value, str):
                raise TypeError(f"layer {index} value for {key!r} must be a str")
            _check_name(key, f"layer {index}")
            merged.setdefault(key, value)
    return merged


class _Resolver:
    def __init__(self, env: dict[str, str], max_depth: int, missing: list[str] | None) -> None:
        self._env = env
        self._max_depth = max_depth
        self._missing = missing

    def expand(self, parts: tuple[Part, ...], stack: tuple[str, ...]) -> str:
        out: list[str] = []
        for part in parts:
            if isinstance(part, Literal):
                out.append(part.text)
            else:
                out.append(self._reference(part, stack))
        return "".join(out)

    def _reference(self, ref: Reference, stack: tuple[str, ...]) -> str:
        name = ref.name
        if name in stack:
            raise CyclicReferenceError((*stack[stack.index(name):], name))
        if len(stack) >= self._max_depth:
            raise EnvResolveError(
                f"reference depth exceeds max_depth={self._max_depth} at {name!r}"
            )
        value = self._env.get(name)
        if ref.default is not None and (value is None or value == ""):
            return self.expand(ref.default, stack)
        if value is None:
            if self._missing is not None:
                self._missing.append(name)
                return ""
            raise MissingVariableError(name, stack)
        if value == "":
            return ""
        try:
            parts = parse_template(value)
        except EnvResolveError as exc:
            raise EnvResolveError(f"variable {name!r}: {exc}") from exc
        return self.expand(parts, (*stack, name))


def resolve_template(
    template: str,
    layers: list[Mapping[str, str]] | tuple[Mapping[str, str], ...],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> str:
    """Resolve ``template`` against ``layers`` and return the resulting string.

    Raises ``MissingVariableError`` for a reference with no value and no default,
    and ``CyclicReferenceError`` for a reference cycle.
    """
    if not isinstance(template, str):
        raise TypeError("template must be a str")
    _check_max_depth(max_depth)
    env = _validate_layers(layers)
    parts = parse_template(template)
    return _Resolver(env, max_depth, None).expand(parts, ())


def missing_keys(
    template: str,
    layers: list[Mapping[str, str]] | tuple[Mapping[str, str], ...],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> tuple[str, ...]:
    """Return the sorted, unique names that ``template`` needs but no layer defines.

    References with a default are not reported.  Cycles and other malformed
    input still raise, exactly as in ``resolve_template``.
    """
    if not isinstance(template, str):
        raise TypeError("template must be a str")
    _check_max_depth(max_depth)
    env = _validate_layers(layers)
    parts = parse_template(template)
    collected: list[str] = []
    _Resolver(env, max_depth, collected).expand(parts, ())
    return tuple(sorted(set(collected)))


def resolve_all(
    layers: list[Mapping[str, str]] | tuple[Mapping[str, str], ...],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> ResolvedEnv:
    """Resolve every variable defined in any layer, sorted by name.

    Fails as a whole if any variable has a missing reference or a cycle.
    """
    _check_max_depth(max_depth)
    env = _validate_layers(layers)
    resolver = _Resolver(env, max_depth, None)
    values = tuple(
        (name, resolver.expand((Reference(name),), ())) for name in sorted(env)
    )
    return ResolvedEnv(values)
