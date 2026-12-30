"""Resolve layered environment variable templates (variant d30b-226).

Layers are mappings of variable name to template, ordered from lowest to highest
precedence: a later layer replaces an earlier value, including with an empty one.
The process environment is never read.

Templates support exactly these forms:

- ``${NAME}``: the resolved value of ``NAME``; an unset name expands to the
  empty string and is reported as missing;
- ``${NAME:-default}``: ``default`` if ``NAME`` is unset or resolves to the empty
  string.  The default is itself a template and is only evaluated when used;
- ``$$``: a literal ``$``.

Any other use of ``$`` raises :class:`TemplateSyntaxError`.  The first unmatched
``}`` closes a default; outside an expression ``}`` is literal text.  Every value
in every layer is syntax-checked, even if it is later overridden.  Error messages
never include values.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

MAX_LENGTH = 65536
"""Longest accepted template, and longest expanded result, in characters."""

MAX_DEPTH = 64
"""Longest accepted chain of nested ``${...}`` expansions."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Invalid input, or a template that cannot be resolved within the limits."""


class TemplateSyntaxError(EnvResolveError):
    """A template contains a malformed or unsupported ``$`` expression."""


class EnvCycleError(EnvResolveError):
    """Variables reference each other; ``cycle`` starts and ends on one name."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__(f"reference cycle: {' -> '.join(cycle)}")
        self.cycle = cycle


@dataclass(frozen=True, order=True)
class MissingKey:
    """An unset variable referenced without a default.

    ``referenced_by`` is the variable whose value holds the reference, or the
    empty string for a reference in the template given to
    :func:`resolve_template`.
    """

    name: str
    referenced_by: str


@dataclass(frozen=True)
class EnvResolution:
    """Every layered variable, resolved, in name order, plus diagnostics."""

    values: Mapping[str, str]
    missing: tuple[MissingKey, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when no referenced variable was missing."""
        return not self.missing


@dataclass(frozen=True)
class TemplateResolution:
    """One expanded template, plus diagnostics for what it referenced."""

    text: str
    missing: tuple[MissingKey, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when no referenced variable was missing."""
        return not self.missing


@dataclass(frozen=True)
class _Reference:
    name: str
    default: tuple[str | _Reference, ...] | None


_Parts = tuple[str | _Reference, ...]


def resolve_layers(layers: Sequence[Mapping[str, str]]) -> EnvResolution:
    """Merge ``layers`` and resolve every variable.

    Raises :class:`EnvResolveError` (or a subclass) on invalid input, reference
    cycles and exceeded limits.
    """
    resolver = _Resolver(_parse_layers(layers))
    values = {name: resolver.variable(name, 0)[0] for name in sorted(resolver.variables)}
    return EnvResolution(MappingProxyType(values), tuple(sorted(resolver.missing)))


def resolve_template(template: str, layers: Sequence[Mapping[str, str]]) -> TemplateResolution:
    """Expand ``template`` against the merged ``layers``.

    Only variables reachable from ``template`` are evaluated, so cycles and
    missing names elsewhere are not reported.  Syntax and types are still checked
    everywhere.  Raises like :func:`resolve_layers`.
    """
    variables = _parse_layers(layers)
    parts = _parse(template, "template")
    resolver = _Resolver(variables)
    text, _ = resolver.expand(parts, "", 0)
    return TemplateResolution(text, tuple(sorted(resolver.missing)))


def _parse_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, _Parts]:
    if not isinstance(layers, (list, tuple)):
        raise EnvResolveError("layers must be a list or tuple of mappings")
    merged: dict[str, _Parts] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} is not a mapping")
        for name in layer:
            if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
                raise EnvResolveError(f"layer {index} has an invalid variable name: {name!r}")
        for name in sorted(layer):
            merged[name] = _parse(layer[name], f"layer {index} value of {name}")
    return merged


def _parse(template: str, where: str) -> _Parts:
    if not isinstance(template, str):
        raise EnvResolveError(f"{where} is not a string")
    if len(template) > MAX_LENGTH:
        raise EnvResolveError(f"{where} is longer than {MAX_LENGTH} characters")
    if "\0" in template:
        raise EnvResolveError(f"{where} contains a NUL character")
    parts, _ = _parse_parts(template, 0, 0, where)
    return parts


def _parse_parts(text: str, pos: int, depth: int, where: str) -> tuple[_Parts, int]:
    """Parse from ``pos`` to the end of ``text`` or of the enclosing default."""
    parts: list[str | _Reference] = []
    while pos < len(text):
        char = text[pos]
        if char == "}" and depth:
            break
        if char != "$":
            parts.append(char)
            pos += 1
            continue
        if text.startswith("$$", pos):
            parts.append("$")
            pos += 2
            continue
        match = _NAME_RE.match(text, pos + 2) if text.startswith("${", pos) else None
        if match is None:
            raise TemplateSyntaxError(f"{where}: invalid '$' expression at offset {pos}")
        start, pos = pos, match.end()
        default: _Parts | None = None
        if text.startswith(":-", pos):
            if depth >= MAX_DEPTH:
                raise EnvResolveError(f"{where}: nesting exceeds {MAX_DEPTH} levels")
            default, pos = _parse_parts(text, pos + 2, depth + 1, where)
        if not text.startswith("}", pos):
            raise TemplateSyntaxError(
                f"{where}: unterminated or unsupported expression at offset {start}"
            )
        parts.append(_Reference(match.group(), default))
        pos += 1
    return tuple(parts), pos


class _Resolver:
    """Memoising expander.

    Each result carries its height, the longest chain of expansions below it, so
    that the depth limit does not depend on the order variables are resolved in.
    """

    def __init__(self, variables: dict[str, _Parts]) -> None:
        self.variables = variables
        self.missing: set[MissingKey] = set()
        self._done: dict[str, tuple[str, int]] = {}
        self._active: list[str] = []

    def variable(self, name: str, depth: int) -> tuple[str, int]:
        if name in self._done:
            _check_depth(depth + self._done[name][1])
            return self._done[name]
        if name in self._active:
            raise EnvCycleError((*self._active[self._active.index(name) :], name))
        self._active.append(name)
        result = self.expand(self.variables[name], name, depth)
        self._active.pop()
        self._done[name] = result
        return result

    def expand(self, parts: _Parts, owner: str, depth: int) -> tuple[str, int]:
        chunks: list[str] = []
        length = height = 0
        for part in parts:
            if isinstance(part, str):
                chunk = part
            else:
                chunk, below = self._reference(part, owner, depth + 1)
                height = max(height, below + 1)
            length += len(chunk)
            if length > MAX_LENGTH:
                raise EnvResolveError(f"expanded value is longer than {MAX_LENGTH} characters")
            chunks.append(chunk)
        return "".join(chunks), height

    def _reference(self, ref: _Reference, owner: str, depth: int) -> tuple[str, int]:
        _check_depth(depth)
        value, height = "", 0
        if ref.name in self.variables:
            value, height = self.variable(ref.name, depth)
        elif ref.default is None:
            self.missing.add(MissingKey(ref.name, owner))
        if not value and ref.default is not None:
            value, default_height = self.expand(ref.default, owner, depth)
            height = max(height, default_height)
        return value, height


def _check_depth(depth: int) -> None:
    if depth > MAX_DEPTH:
        raise EnvResolveError(f"expansion exceeds {MAX_DEPTH} levels")
