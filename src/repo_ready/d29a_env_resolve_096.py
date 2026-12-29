"""Resolve layered environment variable templates such as ``${VAR:-default}``.

``resolve_env(layers)`` takes a sequence of environment-like mappings. The
first layer has the highest priority: a name defined in several layers takes
its value from the earliest one. Every value is a template and may reference
other names with:

- ``${NAME}``: the value of ``NAME``;
- ``${NAME:-default}``: the value of ``NAME`` when it is defined and non-empty,
  otherwise ``default``. The default may itself contain references.

``$`` not followed by ``{`` is literal text, and ``}`` outside a reference is
literal text too.

Names are resolved recursively, so a template may reference a name whose own
value is a template. Reference cycles raise ``EnvCycleError`` with the cycle
path. A reference to a name that is defined nowhere and has no default is
recorded as a ``MissingReference`` naming the template that uses it; the
expansion then uses the empty string, or raises ``MissingEnvKeyError`` when
``strict=True``.

``expand_template(template, layers)`` applies the same rules to a single
template. Results are deterministic: keys and diagnostics are sorted, and
names are resolved in sorted order. Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "MAX_NESTING_DEPTH",
    "MAX_REFERENCE_DEPTH",
    "EnvCycleError",
    "EnvResolveError",
    "EnvTemplateError",
    "Expansion",
    "EnvResolution",
    "MissingEnvKeyError",
    "MissingReference",
    "expand_template",
    "resolve_env",
]

MAX_NESTING_DEPTH = 32
"""Maximum nesting of references inside defaults of a single template."""

MAX_REFERENCE_DEPTH = 100
"""Maximum length of a chain of names resolved through each other."""

_NAME_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for every error raised while resolving templates."""


class EnvTemplateError(EnvResolveError):
    """A template or a layered record is malformed."""


class EnvCycleError(EnvResolveError):
    """Names reference each other in a cycle; ``cycle`` lists the path, first name repeated last."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("environment reference cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class MissingReference:
    """A reference to an undefined name without a default.

    ``owner`` is the layered name whose template holds the reference, or
    ``None`` when the reference is in a template passed to ``expand_template``.
    """

    owner: str | None
    name: str


class MissingEnvKeyError(EnvResolveError):
    """Strict resolution found references to undefined names without defaults."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        self.missing = missing
        described = ", ".join(
            f"{ref.name} (in {ref.owner})" if ref.owner is not None else ref.name for ref in missing
        )
        super().__init__("undefined environment names without defaults: " + described)


@dataclass(frozen=True)
class Expansion:
    """Result of ``expand_template``: the expanded text and the missing references found."""

    value: str
    missing: tuple[MissingReference, ...]


@dataclass(frozen=True)
class EnvResolution:
    """Result of ``resolve_env``: resolved values sorted by name, plus missing references."""

    values: Mapping[str, str]
    missing: tuple[MissingReference, ...]


@dataclass(frozen=True)
class _Reference:
    name: str
    default: tuple[_Part, ...] | None


_Part = str | _Reference


# ---------------------------------------------------------------- validation


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{what} must be str, not {type(name).__name__}")
    if _NAME_PATTERN.fullmatch(name) is None:
        raise EnvTemplateError(f"{what} {name!r} is not a valid environment name")
    return name


def _check_template(template: object) -> str:
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    return template


def _check_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, not {type(layers).__name__}")
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layers[{index}] must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            _check_name(key, f"layers[{index}] key")
            if not isinstance(value, str):
                raise TypeError(f"layers[{index}][{key!r}] must be str, not {type(value).__name__}")
        checked.append(layer)
    return tuple(checked)


def _check_strict(strict: object) -> bool:
    if not isinstance(strict, bool):
        raise TypeError(f"strict must be bool, not {type(strict).__name__}")
    return strict


# ------------------------------------------------------------------- parsing


def _parse_parts(text: str, pos: int, depth: int, nested: bool) -> tuple[tuple[_Part, ...], int]:
    """Parse literal text and references from ``pos``.

    When ``nested`` is true, parsing stops at the unmatched ``}`` that closes
    the enclosing default and returns its position.
    """
    if depth > MAX_NESTING_DEPTH:
        raise EnvTemplateError(f"references nested deeper than {MAX_NESTING_DEPTH} levels at index {pos}")
    parts: list[_Part] = []
    literal: list[str] = []
    length = len(text)
    while pos < length:
        char = text[pos]
        if char == "$" and text.startswith("{", pos + 1):
            if literal:
                parts.append("".join(literal))
                literal = []
            reference, pos = _parse_reference(text, pos, depth)
            parts.append(reference)
        elif nested and char == "}":
            break
        else:
            literal.append(char)
            pos += 1
    if literal:
        parts.append("".join(literal))
    return tuple(parts), pos


def _parse_reference(text: str, pos: int, depth: int) -> tuple[_Reference, int]:
    """Parse ``${NAME}`` or ``${NAME:-default}`` starting at the ``$`` at ``pos``."""
    match = _NAME_PATTERN.match(text, pos + 2)
    if match is None:
        raise EnvTemplateError(f"expected a variable name after '${{' at index {pos}")
    name = match.group(0)
    end = match.end()
    if text.startswith("}", end):
        return _Reference(name, None), end + 1
    if text.startswith(":-", end):
        default, close = _parse_parts(text, end + 2, depth + 1, nested=True)
        if close >= len(text):
            raise EnvTemplateError(f"unterminated reference '${{{name}' at index {pos}")
        return _Reference(name, default), close + 1
    raise EnvTemplateError(f"expected '}}' or ':-' after '{name}' at index {end}")


def _parse_template(template: str) -> tuple[_Part, ...]:
    parts, _ = _parse_parts(template, 0, 0, nested=False)
    return parts


# ----------------------------------------------------------------- resolving


class _Resolver:
    def __init__(self, raw: Mapping[str, str], parsed: Mapping[str, tuple[_Part, ...]]) -> None:
        self._raw = raw
        self._parsed = parsed
        self._memo: dict[str, str] = {}
        self._stack: list[str] = []
        self._missing: set[MissingReference] = set()

    @property
    def missing(self) -> tuple[MissingReference, ...]:
        return tuple(sorted(self._missing, key=lambda ref: (ref.owner or "", ref.name)))

    def value_of(self, name: str) -> str | None:
        """Return the resolved value of a layered name, or ``None`` when it is undefined."""
        if name in self._memo:
            return self._memo[name]
        if name not in self._parsed:
            return None
        if name in self._stack:
            start = self._stack.index(name)
            raise EnvCycleError(tuple(self._stack[start:]) + (name,))
        if len(self._stack) >= MAX_REFERENCE_DEPTH:
            raise EnvResolveError(f"reference chain deeper than {MAX_REFERENCE_DEPTH} names at {name!r}")
        self._stack.append(name)
        try:
            value = self.render(self._parsed[name], owner=name)
        finally:
            self._stack.pop()
        self._memo[name] = value
        return value

    def render(self, parts: tuple[_Part, ...], owner: str | None) -> str:
        pieces: list[str] = []
        for part in parts:
            if isinstance(part, str):
                pieces.append(part)
                continue
            value = self.value_of(part.name)
            if part.default is not None and not value:
                value = self.render(part.default, owner)
            elif value is None:
                self._missing.add(MissingReference(owner, part.name))
                value = ""
            pieces.append(value)
        return "".join(pieces)


def _merge(layers: tuple[Mapping[str, str], ...]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for layer in layers:
        for key, value in layer.items():
            merged.setdefault(key, value)
    return merged


def resolve_env(layers: Sequence[Mapping[str, str]], *, strict: bool = False) -> EnvResolution:
    """Resolve every name in ``layers`` (first layer wins) and return sorted values.

    Raises ``TypeError`` for wrong argument types, ``EnvTemplateError`` for
    invalid names or malformed templates, ``EnvCycleError`` for reference
    cycles, and ``MissingEnvKeyError`` when ``strict`` is true and a reference
    has neither a value nor a default.
    """
    checked = _check_layers(layers)
    strict = _check_strict(strict)
    raw = _merge(checked)
    parsed = {name: _parse_template(raw[name]) for name in sorted(raw)}
    resolver = _Resolver(raw, parsed)
    values = {name: resolver.value_of(name) or "" for name in sorted(raw)}
    missing = resolver.missing
    if strict and missing:
        raise MissingEnvKeyError(missing)
    return EnvResolution(values=values, missing=missing)


def expand_template(template: str, layers: Sequence[Mapping[str, str]], *, strict: bool = False) -> Expansion:
    """Expand one ``template`` against ``layers`` using the rules of ``resolve_env``."""
    checked_template = _check_template(template)
    checked = _check_layers(layers)
    strict = _check_strict(strict)
    raw = _merge(checked)
    parsed = {name: _parse_template(raw[name]) for name in sorted(raw)}
    resolver = _Resolver(raw, parsed)
    value = resolver.render(_parse_template(checked_template), owner=None)
    missing = resolver.missing
    if strict and missing:
        raise MissingEnvKeyError(missing)
    return Expansion(value=value, missing=missing)
