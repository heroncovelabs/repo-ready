"""Resolve layered environment variable templates of the form ``${VAR:-default}``.

Supported syntax inside a template string:

- ``${NAME}`` -- the value of ``NAME``; missing ``NAME`` is a diagnostic error.
- ``${NAME:-default}`` -- the value of ``NAME`` when it is set and non-empty,
  otherwise ``default``.  ``default`` may itself contain ``${...}`` references,
  and is only evaluated when it is actually needed.
- Any other text, including a lone ``$`` or ``}``, is copied literally.

:func:`resolve_env` resolves one template against one environment mapping.
:func:`resolve_mapping` resolves a *layer* of named templates: a reference to a
name defined in the same layer is resolved recursively (with cycle detection),
and any other name is looked up in ``base``.

Errors are all subclasses of :class:`EnvResolveError` (itself a ``ValueError``):
:class:`MalformedTemplateError` for bad syntax, :class:`MissingKeyError` for
unresolved names (listing every missing name, sorted) and
:class:`CycleError` for circular references (carrying the cycle path).
Inputs are validated before use; wrong types raise :class:`TypeError`.
Only the standard library is used and the output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "MAX_DEPTH",
    "CycleError",
    "EnvResolveError",
    "MalformedTemplateError",
    "MissingKeyError",
    "Reference",
    "parse_template",
    "resolve_env",
    "resolve_mapping",
    "find_missing",
]

#: Maximum nesting of references followed while resolving one value.
MAX_DEPTH = 64

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for all resolution errors."""


class MalformedTemplateError(EnvResolveError):
    """A template contains an unterminated or invalid ``${...}`` reference."""

    def __init__(self, template: str, position: int, reason: str) -> None:
        self.template = template
        self.position = position
        self.reason = reason
        super().__init__(f"malformed template at offset {position}: {reason}")


class MissingKeyError(EnvResolveError):
    """One or more referenced names are unset and have no default."""

    def __init__(self, missing: Sequence[str]) -> None:
        self.missing: tuple[str, ...] = tuple(sorted(set(missing)))
        super().__init__("missing environment keys: " + ", ".join(self.missing))


class CycleError(EnvResolveError):
    """A layered template references itself, directly or indirectly."""

    def __init__(self, cycle: Sequence[str]) -> None:
        self.cycle: tuple[str, ...] = tuple(cycle)
        super().__init__("circular reference: " + " -> ".join(self.cycle))


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference inside a template.

    ``default`` is the raw (unresolved) default text, or ``None`` when the
    reference has no ``:-`` clause.
    """

    name: str
    default: str | None


# A parsed template is a tuple of literal strings and Reference objects.
Segment = str | Reference


def _check_template(template: object) -> str:
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    return template


def _check_env(env: object, label: str) -> Mapping[str, str]:
    if not isinstance(env, Mapping):
        raise TypeError(f"{label} must be a Mapping, not {type(env).__name__}")
    for key, value in env.items():
        if not isinstance(key, str):
            raise TypeError(f"{label} keys must be str, not {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"{label} values must be str, not {type(value).__name__} (key {key!r})")
    return env


def parse_template(template: str) -> tuple[Segment, ...]:
    """Split ``template`` into literal text and :class:`Reference` segments.

    Raises :class:`MalformedTemplateError` for unterminated references or
    invalid names. An empty template parses to an empty tuple.
    """
    template = _check_template(template)
    segments: list[Segment] = []
    literal: list[str] = []
    i = 0
    n = len(template)
    while i < n:
        if template.startswith("${", i):
            if literal:
                segments.append("".join(literal))
                literal = []
            ref, i = _parse_reference(template, i)
            segments.append(ref)
        else:
            literal.append(template[i])
            i += 1
    if literal:
        segments.append("".join(literal))
    return tuple(segments)


def _parse_reference(template: str, start: int) -> tuple[Reference, int]:
    """Parse the reference beginning at ``start`` (which points at ``${``)."""
    name_match = _NAME_RE.match(template, start + 2)
    if name_match is None:
        raise MalformedTemplateError(template, start, "reference must start with a valid name")
    name = name_match.group(0)
    pos = name_match.end()
    if pos >= len(template):
        raise MalformedTemplateError(template, start, f"unterminated reference to {name!r}")
    if template[pos] == "}":
        return Reference(name, None), pos + 1
    if not template.startswith(":-", pos):
        raise MalformedTemplateError(template, pos, f"expected '}}' or ':-' after {name!r}")
    default_start = pos + 2
    depth = 0
    i = default_start
    while i < len(template):
        if template.startswith("${", i):
            depth += 1
            i += 2
            continue
        if template[i] == "}":
            if depth == 0:
                return Reference(name, template[default_start:i]), i + 1
            depth -= 1
        i += 1
    raise MalformedTemplateError(template, start, f"unterminated default for {name!r}")


def _check_depth(depth: int, template: str) -> None:
    if depth > MAX_DEPTH:
        raise EnvResolveError(f"reference nesting exceeds {MAX_DEPTH} levels in {template!r}")


def _resolve(
    template: str,
    lookup: Callable[[str], str | None],
    missing: list[str],
    depth: int,
) -> str:
    """Resolve ``template``; unresolved names are appended to ``missing``."""
    _check_depth(depth, template)
    parts: list[str] = []
    for segment in parse_template(template):
        if isinstance(segment, str):
            parts.append(segment)
            continue
        value = lookup(segment.name)
        # An empty value counts as unset only when a default can replace it.
        if value is not None and (value or segment.default is None):
            parts.append(value)
        elif segment.default is not None:
            parts.append(_resolve(segment.default, lookup, missing, depth + 1))
        else:
            missing.append(segment.name)
    return "".join(parts)


def find_missing(template: str, env: Mapping[str, str]) -> tuple[str, ...]:
    """Return the sorted, unique names that ``template`` needs but ``env`` lacks.

    Names with a default are not reported, and a default's own references are
    checked only when that default is used.  Never raises for missing keys.
    """
    template = _check_template(template)
    env = _check_env(env, "env")
    missing: list[str] = []
    _resolve(template, lambda name: env.get(name), missing, 0)
    return tuple(sorted(set(missing)))


def resolve_env(template: str, env: Mapping[str, str]) -> str:
    """Resolve ``template`` against ``env``.

    An empty or unset variable falls back to the ``:-`` default when one is
    given. Raises :class:`MissingKeyError` listing every unresolved name.
    """
    template = _check_template(template)
    env = _check_env(env, "env")
    missing: list[str] = []
    value = _resolve(template, lambda name: env.get(name), missing, 0)
    if missing:
        raise MissingKeyError(missing)
    return value


def resolve_mapping(
    templates: Mapping[str, str],
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Resolve every template in a layer, returning a dict sorted by key.

    A reference to a name defined in ``templates`` uses that name's resolved
    value (recursively). Any other name is looked up in ``base``; ``None``
    means no base layer. Raises :class:`CycleError` for circular references
    and :class:`MissingKeyError` (all missing names at once) otherwise.
    """
    templates = _check_env(templates, "templates")
    for key in templates:
        if not _NAME_RE.fullmatch(key):
            raise ValueError(f"invalid template name: {key!r}")
    if base is None:
        base_env: Mapping[str, str] = {}
    else:
        base_env = _check_env(base, "base")

    cache: dict[str, str] = {}
    missing: list[str] = []
    stack: list[str] = []

    def lookup_in(name: str) -> str | None:
        if name in templates:
            return resolve_name(name)
        return base_env.get(name)

    def resolve_name(name: str) -> str:
        if name in cache:
            return cache[name]
        if name in stack:
            cycle = stack[stack.index(name):] + [name]
            raise CycleError(cycle)
        if len(stack) >= MAX_DEPTH:
            raise EnvResolveError(f"reference nesting exceeds {MAX_DEPTH} levels at {name!r}")
        stack.append(name)
        try:
            value = _resolve(templates[name], lookup_in, missing, 0)
        finally:
            stack.pop()
        cache[name] = value
        return value

    result: dict[str, str] = {}
    for name in sorted(templates):
        result[name] = resolve_name(name)
    if missing:
        raise MissingKeyError(missing)
    return result
