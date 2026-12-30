"""Resolve layered environment variable templates such as ``${VAR:-default}``.

Templates are plain strings in which ``${NAME}`` references an environment
variable and ``${NAME:-default}`` falls back to ``default`` when ``NAME`` is not
defined.  A default may itself contain references.  A lone ``$`` or ``}`` is
literal text; ``\\${`` is not an escape.

Lookup order for a referenced name ``N``:

1. ``layers`` are searched from the last (highest precedence) to the first;
   a layered value is used literally and is not expanded again.
2. ``templates`` are searched next; the template's own value is expanded
   recursively.  Cycles (including self references) raise
   :class:`EnvCycleError`.
3. If the reference has a default, the default is expanded.
4. Otherwise :class:`EnvMissingVariableError` is raised, carrying the name and
   the chain of template keys that led to it.

:func:`resolve_env` resolves every key of ``templates`` (sorted by name) and
returns a :class:`ResolvedEnv`, so output order never depends on dict insertion
order.  Inputs are validated up front: wrong container or element types raise
:class:`TypeError`; malformed names or templates raise :class:`EnvTemplateError`.
Everything is standard library only and nothing reads ``os.environ``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "MAX_NESTING_DEPTH",
    "MAX_REFERENCE_DEPTH",
    "EnvCycleError",
    "EnvMissingVariableError",
    "EnvResolveError",
    "EnvTemplateError",
    "ResolvedEnv",
    "resolve_env",
    "resolve_value",
]

MAX_REFERENCE_DEPTH = 64
"""Maximum number of templates expanded inside one another."""

MAX_NESTING_DEPTH = 32
"""Maximum nesting of ``${...:-...}`` defaults inside one template."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for every error raised while resolving templates."""


class EnvTemplateError(EnvResolveError):
    """A variable name or template string is malformed."""


class EnvCycleError(EnvResolveError):
    """Templates reference each other in a loop.

    ``cycle`` lists the template keys in order, starting and ending with the
    key that closes the loop, e.g. ``("A", "B", "A")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("circular environment reference: " + " -> ".join(cycle))


class EnvMissingVariableError(EnvResolveError):
    """A reference has no value, no template and no default.

    ``name`` is the missing variable; ``chain`` is the tuple of template keys
    being expanded when the lookup failed (empty for a bare value).
    """

    def __init__(self, name: str, chain: tuple[str, ...]) -> None:
        self.name = name
        self.chain = chain
        where = f" (referenced from {' -> '.join(chain)})" if chain else ""
        super().__init__(f"undefined environment variable {name!r}{where}")


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Part, ...] | None


_Part = Union[str, _Ref]


@dataclass(frozen=True)
class ResolvedEnv:
    """Resolved values as ``(name, value)`` pairs sorted by name."""

    values: tuple[tuple[str, str], ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.values, tuple):
            raise TypeError("values must be a tuple of (name, value) pairs")
        previous: str | None = None
        for item in self.values:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError("each value must be a (name, value) pair")
            name, value = item
            if not isinstance(name, str) or not isinstance(value, str):
                raise TypeError("names and values must be str")
            if _NAME_RE.fullmatch(name) is None:
                raise EnvTemplateError(f"invalid environment variable name: {name!r}")
            if previous is not None and name <= previous:
                raise EnvTemplateError("values must be sorted by name without duplicates")
            previous = name

    def as_dict(self) -> dict[str, str]:
        """Return the values as a new dict, in sorted key order."""
        return dict(self.values)


def _check_name(name: str) -> None:
    if _NAME_RE.fullmatch(name) is None:
        raise EnvTemplateError(f"invalid environment variable name: {name!r}")


def _check_mapping(value: object, what: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{what} must be a mapping of str to str, not {type(value).__name__}")
    checked: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError(f"{what} keys must be str, not {type(key).__name__}")
        if not isinstance(item, str):
            raise TypeError(f"{what}[{key!r}] must be str, not {type(item).__name__}")
        _check_name(key)
        checked[key] = item
    return checked


def _check_layers(layers: object) -> list[dict[str, str]]:
    if layers is None:
        return []
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, not {type(layers).__name__}")
    return [_check_mapping(layer, f"layers[{index}]") for index, layer in enumerate(layers)]


def _check_templates(templates: object) -> dict[str, str]:
    if templates is None:
        return {}
    return _check_mapping(templates, "templates")


def _parse(text: str, pos: int, depth: int, in_default: bool) -> tuple[list[_Part], int]:
    """Parse ``text`` from ``pos``; stop at end, or at ``}`` when inside a default."""
    parts: list[_Part] = []
    buf: list[str] = []
    while pos < len(text):
        if in_default and text[pos] == "}":
            break
        if text.startswith("${", pos):
            if buf:
                parts.append("".join(buf))
                buf = []
            match = _NAME_RE.match(text, pos + 2)
            if match is None:
                raise EnvTemplateError(f"invalid variable reference at offset {pos}")
            name = match.group(0)
            pos = match.end()
            if text.startswith("}", pos):
                parts.append(_Ref(name, None))
                pos += 1
            elif text.startswith(":-", pos):
                if depth + 1 > MAX_NESTING_DEPTH:
                    raise EnvTemplateError("default values are nested too deeply")
                default, pos = _parse(text, pos + 2, depth + 1, in_default=True)
                if pos >= len(text) or text[pos] != "}":
                    raise EnvTemplateError(f"unterminated reference to {name!r}")
                parts.append(_Ref(name, tuple(default)))
                pos += 1
            else:
                raise EnvTemplateError(f"invalid variable reference {name!r} at offset {pos}")
        else:
            buf.append(text[pos])
            pos += 1
    if buf:
        parts.append("".join(buf))
    return parts, pos


def _parse_template(text: str) -> tuple[_Part, ...]:
    parts, _ = _parse(text, 0, 0, in_default=False)
    return tuple(parts)


class _Resolver:
    """Expands parsed templates against layers and templates with cycle checks."""

    def __init__(self, parsed: dict[str, tuple[_Part, ...]], layers: list[dict[str, str]]) -> None:
        self._parsed = parsed
        self._layers = layers
        self._memo: dict[str, str] = {}
        self._stack: list[str] = []

    def lookup(self, name: str) -> str | None:
        """Return the value of ``name`` or ``None`` when it is not defined."""
        for layer in reversed(self._layers):
            if name in layer:
                return layer[name]
        if name not in self._parsed:
            return None
        if name in self._memo:
            return self._memo[name]
        if name in self._stack:
            start = self._stack.index(name)
            raise EnvCycleError(tuple(self._stack[start:]) + (name,))
        if len(self._stack) >= MAX_REFERENCE_DEPTH:
            raise EnvTemplateError(
                f"template references are nested more than {MAX_REFERENCE_DEPTH} deep"
            )
        self._stack.append(name)
        try:
            value = self.expand(self._parsed[name])
        finally:
            self._stack.pop()
        self._memo[name] = value
        return value

    def expand(self, parts: tuple[_Part, ...]) -> str:
        out: list[str] = []
        for part in parts:
            if isinstance(part, str):
                out.append(part)
                continue
            value = self.lookup(part.name)
            if value is None:
                if part.default is None:
                    raise EnvMissingVariableError(part.name, tuple(self._stack))
                value = self.expand(part.default)
            out.append(value)
        return "".join(out)


def resolve_value(
    text: str,
    templates: Mapping[str, str] | None = None,
    layers: Sequence[Mapping[str, str]] | None = None,
) -> str:
    """Expand one template string against ``templates`` and ``layers``.

    ``None`` means "not given" for both containers.  Raises
    :class:`TypeError` for wrong argument types, :class:`EnvTemplateError` for
    malformed text, :class:`EnvCycleError` and :class:`EnvMissingVariableError`
    during expansion.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    checked_templates = _check_templates(templates)
    checked_layers = _check_layers(layers)
    parsed = {key: _parse_template(value) for key, value in sorted(checked_templates.items())}
    resolver = _Resolver(parsed, checked_layers)
    return resolver.expand(_parse_template(text))


def resolve_env(
    templates: Mapping[str, str] | None,
    layers: Sequence[Mapping[str, str]] | None = None,
) -> ResolvedEnv:
    """Resolve every template key, sorted by name.

    A key present in a layer takes that layer's literal value; otherwise the
    template is expanded.  Templates are parsed in sorted key order, so the
    first malformed template reported is deterministic.
    """
    checked_templates = _check_templates(templates)
    checked_layers = _check_layers(layers)
    parsed: dict[str, tuple[_Part, ...]] = {}
    for key in sorted(checked_templates):
        try:
            parsed[key] = _parse_template(checked_templates[key])
        except EnvTemplateError as exc:
            raise EnvTemplateError(f"template {key!r}: {exc}") from exc
    resolver = _Resolver(parsed, checked_layers)
    pairs: list[tuple[str, str]] = []
    for key in sorted(parsed):
        pairs.append((key, resolver.lookup(key) or ""))
    return ResolvedEnv(tuple(pairs))
