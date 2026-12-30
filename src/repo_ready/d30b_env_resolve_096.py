"""Resolve layered environment variable templates (variant d30b-096).

A template is a string that may contain references of the form::

    ${NAME}              # required reference
    ${NAME:-default}     # reference with fallback

The fallback is used when ``NAME`` is unset *or empty*.  Fallbacks may
themselves contain references (``${A:-${B:-x}}``).  Any text that is not a
``${...}`` reference (including a lone ``$`` or ``}``) is literal.

Layers are given as two mappings:

- ``environ``: plain values (never expanded), the base layer;
- ``templates``: name -> template string, which take precedence over
  ``environ`` and may reference each other.

Resolution is deterministic: results are returned sorted by name and the
first failing name in sorted order is the one reported.  Reference cycles and
references to keys that are defined nowhere raise diagnostics that carry the
reference path.  Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "MAX_CHAIN_DEPTH",
    "MAX_NESTING_DEPTH",
    "CycleError",
    "EnvResolveError",
    "MissingKeyError",
    "Literal",
    "Ref",
    "TemplateSyntaxError",
    "missing_keys",
    "parse_template",
    "resolve_env",
]

MAX_NESTING_DEPTH = 32
"""Maximum nesting of ``${X:-...}`` fallbacks inside one template."""

MAX_CHAIN_DEPTH = 256
"""Maximum number of templates expanded through one another."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for resolution failures caused by the input data."""


class TemplateSyntaxError(EnvResolveError):
    """A template is malformed; ``position`` is the offset of the problem."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at offset {position}")
        self.position = position


class MissingKeyError(EnvResolveError):
    """A required key is unset.

    ``key`` is the missing name and ``path`` the chain of names through which
    it was reached (the first element is the template being resolved).
    """

    def __init__(self, key: str, path: tuple[str, ...]) -> None:
        self.key = key
        self.path = path
        via = " -> ".join(path)
        super().__init__(f"missing environment key {key!r} (referenced via {via})")


class CycleError(EnvResolveError):
    """Templates reference each other in a loop; ``cycle`` lists the loop."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("reference cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class Literal:
    """Literal text inside a template."""

    text: str


@dataclass(frozen=True)
class Ref:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` for a required reference, otherwise the parsed
    fallback (which may contain further references).
    """

    name: str
    default: tuple[Part, ...] | None


Part = Union[Literal, Ref]


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0

    def parse(self, depth: int, in_default: bool) -> tuple[Part, ...]:
        parts: list[Part] = []
        buf: list[str] = []
        text = self.text
        while self.pos < len(text):
            char = text[self.pos]
            if char == "}" and in_default:
                break
            if char == "$" and text.startswith("${", self.pos):
                if buf:
                    parts.append(Literal("".join(buf)))
                    buf = []
                parts.append(self._ref(depth))
                continue
            buf.append(char)
            self.pos += 1
        if buf:
            parts.append(Literal("".join(buf)))
        return tuple(parts)

    def _ref(self, depth: int) -> Ref:
        start = self.pos
        if depth >= MAX_NESTING_DEPTH:
            raise TemplateSyntaxError("references nested too deeply", start)
        self.pos += 2  # skip "${"
        match = _NAME_RE.match(self.text, self.pos)
        if match is None:
            raise TemplateSyntaxError("expected variable name after '${'", self.pos)
        name = match.group(0)
        self.pos = match.end()
        if self.text.startswith("}", self.pos):
            self.pos += 1
            return Ref(name, None)
        if not self.text.startswith(":-", self.pos):
            raise TemplateSyntaxError(f"expected '}}' or ':-' after {name!r}", self.pos)
        self.pos += 2
        default = self.parse(depth + 1, in_default=True)
        if not self.text.startswith("}", self.pos):
            raise TemplateSyntaxError(f"unterminated reference to {name!r}", start)
        self.pos += 1
        return Ref(name, default)


def parse_template(text: str) -> tuple[Part, ...]:
    """Parse one template string into literal and reference parts.

    Raises ``TypeError`` for a non-string and :class:`TemplateSyntaxError`
    for malformed references.
    """
    if not isinstance(text, str):
        raise TypeError(f"template must be str, not {type(text).__name__}")
    parser = _Parser(text)
    parts = parser.parse(0, in_default=False)
    return parts


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{what} name must be str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvResolveError(f"invalid {what} name {name!r}")
    return name


def _check_mapping(value: object, what: str) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{what} must be a mapping, not {type(value).__name__}")
    checked: dict[str, str] = {}
    for key, item in value.items():
        _check_name(key, what)
        if not isinstance(item, str):
            raise TypeError(f"{what}[{key!r}] must be str, not {type(item).__name__}")
        checked[key] = item
    return checked


class _Resolver:
    def __init__(
        self,
        templates: Mapping[str, str],
        environ: Mapping[str, str],
        missing: list[MissingKeyError] | None,
    ) -> None:
        self.environ = environ
        self.parsed = {name: parse_template(text) for name, text in templates.items()}
        # None: raise on the first missing key; list: collect and continue.
        self.missing = missing

    def expand(self, parts: tuple[Part, ...], path: tuple[str, ...]) -> str:
        out: list[str] = []
        for part in parts:
            if isinstance(part, Literal):
                out.append(part.text)
            else:
                out.append(self.reference(part, path))
        return "".join(out)

    def lookup(self, name: str, path: tuple[str, ...]) -> str | None:
        if name in path:
            raise CycleError(path[path.index(name):] + (name,))
        if len(path) >= MAX_CHAIN_DEPTH:
            raise EnvResolveError(f"reference chain longer than {MAX_CHAIN_DEPTH}")
        if name in self.parsed:
            return self.expand(self.parsed[name], path + (name,))
        return self.environ.get(name)

    def reference(self, ref: Ref, path: tuple[str, ...]) -> str:
        value = self.lookup(ref.name, path)
        if value is not None and (value != "" or ref.default is None):
            return value
        if ref.default is not None:
            return self.expand(ref.default, path)
        error = MissingKeyError(ref.name, path)
        if self.missing is None:
            raise error
        self.missing.append(error)
        return ""


def resolve_env(
    templates: Mapping[str, str],
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Resolve every template and return ``{name: value}`` sorted by name.

    ``environ`` defaults to no values.  Raises ``TypeError`` for wrong
    argument types, :class:`EnvResolveError` for invalid names, and
    :class:`TemplateSyntaxError`, :class:`MissingKeyError` or
    :class:`CycleError` for bad templates.  The first problem in sorted name
    order is raised.
    """
    checked_templates = _check_mapping(templates, "templates")
    checked_environ = _check_mapping({} if environ is None else environ, "environ")
    resolver = _Resolver(checked_templates, checked_environ, None)
    return {
        name: resolver.expand(resolver.parsed[name], (name,))
        for name in sorted(checked_templates)
    }


def missing_keys(
    templates: Mapping[str, str],
    environ: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Return the sorted unique names of required keys that are unset.

    Every reached reference is examined rather than stopping at the first
    one.  Fallbacks are only examined when they are used, so a key that only
    appears in an unused fallback is not reported.  Syntax errors and cycles
    still raise, as in :func:`resolve_env`.
    """
    checked_templates = _check_mapping(templates, "templates")
    checked_environ = _check_mapping({} if environ is None else environ, "environ")
    collected: list[MissingKeyError] = []
    resolver = _Resolver(checked_templates, checked_environ, collected)
    for name in sorted(checked_templates):
        resolver.expand(resolver.parsed[name], (name,))
    return tuple(sorted({error.key for error in collected}))
