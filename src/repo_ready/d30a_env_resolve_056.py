"""Resolve layered environment variable templates.

A template is a string that may contain references of the form

- ``${NAME}``           -- the value of ``NAME``; an error if ``NAME`` is unknown;
- ``${NAME:-default}``  -- the value of ``NAME`` when it is set and non-empty,
  otherwise ``default``.  ``default`` may itself contain references.

Any other ``$`` is literal text.  ``$`` followed by ``{`` must start a valid
reference; malformed references raise :class:`EnvSyntaxError`.

:func:`resolve_env` resolves a *layer* of templates (a mapping of key to
template) on top of an optional *base* mapping of already-concrete values.
A key defined in the layer takes precedence over the base and is itself
resolved as a template; a key only present in the base is used verbatim.
Every template in the layer is parsed and resolved, so a problem in an
unused record is still reported.  The result lists only the layer's keys,
sorted by name.

Errors are all subclasses of :class:`EnvResolveError` (itself a
``ValueError``):

- :class:`EnvSyntaxError` -- a template is malformed;
- :class:`EnvCycleError` -- templates reference each other in a loop;
- :class:`MissingKeyError` -- a reference has no value and no default.

Wrongly typed arguments raise :class:`TypeError`.  The module is pure stdlib
and never reads ``os.environ``; callers pass the mappings explicitly.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional, Union

__all__ = [
    "MAX_DEPTH",
    "EnvCycleError",
    "EnvReference",
    "EnvResolveError",
    "EnvSyntaxError",
    "MissingKeyError",
    "ResolvedEnv",
    "parse_template",
    "resolve_env",
]

MAX_DEPTH = 64
"""Maximum nesting of references followed while resolving one key."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for all resolution errors."""


class EnvSyntaxError(EnvResolveError):
    """A template contains a malformed ``${...}`` reference."""

    def __init__(self, message: str, index: int) -> None:
        super().__init__(f"{message} at index {index}")
        self.index = index


class EnvCycleError(EnvResolveError):
    """Templates reference each other in a loop.

    ``path`` lists the keys of the loop; the first and last entries are equal.
    """

    def __init__(self, path: tuple[str, ...]) -> None:
        super().__init__("cyclic reference: " + " -> ".join(path))
        self.path = path


class MissingKeyError(EnvResolveError):
    """A reference names a variable that has no value and no default.

    ``key`` is the missing name; ``path`` lists the keys whose resolution led
    to the reference, outermost first (empty for a reference at top level).
    """

    def __init__(self, key: str, path: tuple[str, ...]) -> None:
        chain = " -> ".join(path + (key,)) if path else f"(top level) -> {key}"
        super().__init__(f"missing environment key {key!r} (reference chain: {chain})")
        self.key = key
        self.path = path


@dataclass(frozen=True)
class EnvReference:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when no default was given, otherwise the parsed
    parts of the default text (which may be empty).
    """

    name: str
    default: Optional[tuple[Union[str, "EnvReference"], ...]] = None


@dataclass(frozen=True)
class ResolvedEnv:
    """Resolved layer: ``values`` holds ``(key, value)`` pairs sorted by key."""

    values: tuple[tuple[str, str], ...]

    def as_dict(self) -> dict[str, str]:
        """Return the resolved values as a new dict (in sorted key order)."""
        return dict(self.values)


def _check_str(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be str, not {type(value).__name__}")
    return value


def _check_name(value: object, label: str) -> str:
    _check_str(value, label)
    if _NAME_RE.fullmatch(value) is None:
        raise ValueError(f"{label} {value!r} is not a valid environment variable name")
    return value


def _check_mapping(value: object, label: str) -> Mapping[object, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping, not {type(value).__name__}")
    return value


def _parse(text: str, pos: int, nested: bool) -> tuple[tuple[Union[str, EnvReference], ...], int]:
    """Parse ``text`` from ``pos``.

    At top level the whole string is consumed.  When ``nested`` (inside a
    default) parsing stops at the unmatched ``}`` and returns its index.
    """
    parts: list[Union[str, EnvReference]] = []
    buf: list[str] = []
    i = pos
    while i < len(text):
        ch = text[i]
        if nested and ch == "}":
            break
        if ch == "$" and text.startswith("${", i):
            if buf:
                parts.append("".join(buf))
                buf = []
            ref, i = _parse_reference(text, i + 2)
            parts.append(ref)
            continue
        buf.append(ch)
        i += 1
    else:
        if nested:
            raise EnvSyntaxError("unclosed '${' default", pos)
    if buf:
        parts.append("".join(buf))
    return tuple(parts), i


def _parse_reference(text: str, start: int) -> tuple[EnvReference, int]:
    """Parse a reference whose name begins at ``start`` (just after ``${``)."""
    match = _NAME_RE.match(text, start)
    if match is None:
        raise EnvSyntaxError("expected a variable name after '${'", start)
    name = match.group()
    end = match.end()
    if text.startswith("}", end):
        return EnvReference(name), end + 1
    if text.startswith(":-", end):
        default, close = _parse(text, end + 2, nested=True)
        # _parse(nested=True) only returns on '}' or raises at end of text.
        return EnvReference(name, default), close + 1
    raise EnvSyntaxError(f"expected '}}' or ':-' after {name!r}", end)


def parse_template(template: str) -> tuple[Union[str, EnvReference], ...]:
    """Split ``template`` into literal strings and :class:`EnvReference` parts.

    Adjacent literal text is merged, and no empty literal parts are produced.
    Raises :class:`TypeError` for a non-str argument and
    :class:`EnvSyntaxError` for a malformed reference.
    """
    _check_str(template, "template")
    parts, _ = _parse(template, 0, nested=False)
    return parts


class _Resolver:
    def __init__(
        self,
        parsed: dict[str, tuple[Union[str, EnvReference], ...]],
        base: dict[str, str],
    ) -> None:
        self._parsed = parsed
        self._base = base
        self._cache: dict[str, str] = {}
        self._stack: list[str] = []

    def resolve(self, name: str) -> str:
        if name in self._cache:
            return self._cache[name]
        if name in self._stack:
            idx = self._stack.index(name)
            raise EnvCycleError(tuple(self._stack[idx:]) + (name,))
        if len(self._stack) >= MAX_DEPTH:
            raise EnvResolveError(
                f"reference chain deeper than {MAX_DEPTH} at {name!r}"
            )
        self._stack.append(name)
        try:
            value = self._render(self._parsed[name])
        finally:
            self._stack.pop()
        self._cache[name] = value
        return value

    def _render(self, parts: tuple[Union[str, EnvReference], ...]) -> str:
        out: list[str] = []
        for part in parts:
            if isinstance(part, str):
                out.append(part)
            else:
                out.append(self._reference(part))
        return "".join(out)

    def _reference(self, ref: EnvReference) -> str:
        if ref.name in self._parsed:
            value: Optional[str] = self.resolve(ref.name)
        else:
            value = self._base.get(ref.name)
        if ref.default is None:
            if value is None:
                raise MissingKeyError(ref.name, tuple(self._stack))
            return value
        if value is None or value == "":
            return self._render(ref.default)
        return value


def resolve_env(
    templates: Mapping[str, str],
    base: Optional[Mapping[str, str]] = None,
) -> ResolvedEnv:
    """Resolve the ``templates`` layer on top of the ``base`` layer.

    ``templates`` maps variable names to template strings.  ``base`` maps
    names to concrete values; ``None`` means no base layer.  Every key and
    value of both mappings is validated before resolution.  Raises
    :class:`TypeError` for wrongly typed arguments, :class:`ValueError` for an
    invalid variable name, and :class:`EnvResolveError` subclasses for
    template problems.
    """
    _check_mapping(templates, "templates")
    base_items: dict[str, str] = {}
    if base is not None:
        _check_mapping(base, "base")
        for key, value in base.items():
            _check_name(key, "base key")
            base_items[key] = _check_str(value, f"base value for {key!r}")

    parsed: dict[str, tuple[Union[str, EnvReference], ...]] = {}
    for key, template in templates.items():
        _check_name(key, "template key")
        _check_str(template, f"template for {key!r}")
        parsed[key] = parse_template(template)

    resolver = _Resolver(parsed, base_items)
    values = tuple((name, resolver.resolve(name)) for name in sorted(parsed))
    return ResolvedEnv(values=values)
