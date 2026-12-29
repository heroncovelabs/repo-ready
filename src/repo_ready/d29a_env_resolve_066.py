"""Resolve layered environment variable templates (variant d29a-066).

Templates use the shell-like forms ``${NAME}`` and ``${NAME:-default}``.  The
default part may itself contain references, so ``${A:-${B:-x}}`` is valid.
A ``$`` that is not followed by ``{`` is literal text.

``resolve_env(layers, environ)`` resolves every key of the layers:

- ``layers`` is a sequence of mappings ``name -> template``.  When a name is
  defined in several layers, the earliest layer wins.  A reference to a name
  defined in the layers is expanded recursively.
- ``environ`` is a mapping of literal values (never expanded).  It is consulted
  for references that are not defined in any layer.
- A reference uses its default when the name is unset, or when its value is
  empty and a default is given.  An empty value with no default stays ``""``.

Errors:

- wrong types raise :class:`TypeError`;
- malformed names, templates or records raise :class:`EnvTemplateError` or
  :class:`EnvResolveError` (both subclass :class:`ValueError`);
- a reference cycle raises :class:`EnvCycleError` with the cycle path;
- a reference to a name that is neither in the layers, in ``environ`` nor
  given a default is reported as a :class:`MissingReference` diagnostic.  The
  keys that depend on it are listed as ``unresolved`` instead of raising.

Error messages name variables and positions but never echo values, because
values may be secrets.  Results are sorted and deterministic.  The module uses
only the standard library and never reads the process environment on its own.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "EnvCycleError",
    "EnvReference",
    "EnvResolveError",
    "EnvResolution",
    "EnvTemplateError",
    "MissingReference",
    "Segment",
    "parse_template",
    "resolve_env",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for invalid records and unresolvable templates."""


class EnvTemplateError(EnvResolveError):
    """A template string is malformed (unclosed reference, bad name, ...)."""


class EnvCycleError(EnvResolveError):
    """A layer name references itself, directly or through other names.

    ``cycle`` holds the names along the cycle, starting and ending with the
    same name, e.g. ``("A", "B", "A")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle: tuple[str, ...] = cycle
        super().__init__("environment template cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class EnvReference:
    """A ``${name}`` or ``${name:-default}`` reference inside a template."""

    name: str
    default: tuple[Segment, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("reference name must be str")
        if _NAME_RE.fullmatch(self.name) is None:
            raise EnvTemplateError(f"invalid variable name {self.name!r}")
        if self.default is not None:
            if not isinstance(self.default, tuple):
                raise TypeError("reference default must be a tuple of segments or None")
            for segment in self.default:
                if not isinstance(segment, (str, EnvReference)):
                    raise TypeError("reference default segments must be str or EnvReference")


Segment = Union[str, EnvReference]


@dataclass(frozen=True)
class MissingReference:
    """A reference to ``name`` from the key ``referenced_by`` that has no value."""

    name: str
    referenced_by: str


@dataclass(frozen=True)
class EnvResolution:
    """Result of :func:`resolve_env`.

    ``values`` maps each fully resolved layer name to its value, sorted by name.
    ``unresolved`` lists the layer names that depend on a missing reference,
    sorted.  ``missing`` lists the missing references, sorted and unique.
    """

    values: Mapping[str, str] = field(default_factory=dict)
    missing: tuple[MissingReference, ...] = ()
    unresolved: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """True when every layer name resolved without missing references."""
        return not self.missing and not self.unresolved


def _parse(text: str, pos: int, nested: bool) -> tuple[tuple[Segment, ...], int]:
    segments: list[Segment] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            segments.append("".join(buf))
            buf.clear()

    while pos < len(text):
        if text.startswith("${", pos):
            flush()
            match = _NAME_RE.match(text, pos + 2)
            if match is None:
                raise EnvTemplateError(f"invalid variable name at offset {pos + 2}")
            name = match.group()
            end = match.end()
            if end < len(text) and text[end] == "}":
                segments.append(EnvReference(name))
                pos = end + 1
            elif text.startswith(":-", end):
                default, close = _parse(text, end + 2, True)
                segments.append(EnvReference(name, default))
                pos = close + 1
            else:
                raise EnvTemplateError(
                    f"expected '}}' or ':-' after variable {name!r} at offset {end}"
                )
        elif nested and text[pos] == "}":
            flush()
            return tuple(segments), pos
        else:
            buf.append(text[pos])
            pos += 1

    if nested:
        raise EnvTemplateError("unterminated default in variable reference")
    flush()
    return tuple(segments), pos


def parse_template(text: str) -> tuple[Segment, ...]:
    """Parse a template into literal strings and :class:`EnvReference` items.

    Adjacent literal text is merged, and an empty template gives ``()``.
    Raises :class:`TypeError` for a non-str argument and
    :class:`EnvTemplateError` for malformed syntax.
    """
    if not isinstance(text, str):
        raise TypeError("template must be str")
    segments, _ = _parse(text, 0, False)
    return segments


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{what} name must be str")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvResolveError(f"invalid {what} name {name!r}")
    return name


class _Resolver:
    def __init__(self, layers: list[Mapping[str, str]], environ: Mapping[str, str]) -> None:
        templates: dict[str, str] = {}
        for layer in layers:
            for name, template in layer.items():
                templates.setdefault(name, template)
        self._segments: dict[str, tuple[Segment, ...]] = {}
        for name in sorted(templates):
            self._segments[name] = parse_template(templates[name])
        self._environ = environ
        self._memo: dict[str, str | None] = {}
        self._missing: set[MissingReference] = set()

    @property
    def names(self) -> list[str]:
        return sorted(self._segments)

    @property
    def missing(self) -> set[MissingReference]:
        return self._missing

    def resolve_key(self, name: str, stack: tuple[str, ...]) -> str | None:
        """Resolve a layer name; ``None`` means unresolved (already reported)."""
        if name in self._memo:
            return self._memo[name]
        if name in stack:
            raise EnvCycleError(stack[stack.index(name):] + (name,))
        value = self._expand(self._segments[name], name, stack + (name,))
        self._memo[name] = value
        return value

    def _expand(self, segments: tuple[Segment, ...], owner: str, stack: tuple[str, ...]) -> str | None:
        parts: list[str] = []
        complete = True
        for segment in segments:
            if isinstance(segment, str):
                parts.append(segment)
                continue
            value = self._lookup(segment, owner, stack)
            if value is None:
                complete = False
            else:
                parts.append(value)
        return "".join(parts) if complete else None

    def _lookup(self, ref: EnvReference, owner: str, stack: tuple[str, ...]) -> str | None:
        if ref.name in self._segments:
            value = self.resolve_key(ref.name, stack)
        elif ref.name in self._environ:
            value = self._environ[ref.name]
        else:
            value = None
            if ref.default is None:
                self._missing.add(MissingReference(ref.name, owner))
                return None
            return self._expand(ref.default, owner, stack)
        if value is None:
            return None
        if value != "" or ref.default is None:
            return value
        return self._expand(ref.default, owner, stack)


def _validate_layers(layers: object) -> list[Mapping[str, str]]:
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    checked: list[Mapping[str, str]] = []
    for layer in layers:
        if not isinstance(layer, Mapping):
            raise TypeError("each layer must be a mapping of name to template")
        for name, template in layer.items():
            _check_name(name, "layer")
            if not isinstance(template, str):
                raise TypeError(f"template for {name!r} must be str")
        checked.append(layer)
    return checked


def _validate_environ(environ: object) -> Mapping[str, str]:
    if environ is None:
        return {}
    if not isinstance(environ, Mapping):
        raise TypeError("environ must be a mapping or None")
    for name, value in environ.items():
        _check_name(name, "environ")
        if not isinstance(value, str):
            raise TypeError(f"environ value for {name!r} must be str")
    return environ


def resolve_env(
    layers: Sequence[Mapping[str, str]],
    environ: Mapping[str, str] | None = None,
) -> EnvResolution:
    """Resolve every name in ``layers`` against the layers and ``environ``.

    ``environ=None`` means no environment is given.  Earlier layers take
    precedence over later ones.  See the module docstring for the rules.
    Raises :class:`TypeError` for wrong argument types,
    :class:`EnvResolveError` / :class:`EnvTemplateError` for malformed records,
    and :class:`EnvCycleError` for reference cycles.  Missing references are
    reported in the result instead of being raised.
    """
    checked_layers = _validate_layers(layers)
    checked_environ = _validate_environ(environ)
    resolver = _Resolver(checked_layers, checked_environ)
    values: dict[str, str] = {}
    unresolved: list[str] = []
    try:
        for name in resolver.names:
            value = resolver.resolve_key(name, ())
            if value is None:
                unresolved.append(name)
            else:
                values[name] = value
    except RecursionError:
        raise EnvResolveError("environment template nesting is too deep") from None
    missing = tuple(sorted(resolver.missing, key=lambda m: (m.referenced_by, m.name)))
    return EnvResolution(values=values, missing=missing, unresolved=tuple(unresolved))
