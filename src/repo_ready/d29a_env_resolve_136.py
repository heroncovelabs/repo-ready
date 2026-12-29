"""Resolve layered environment variable templates (``${VAR:-default}``).

A template is plain text in which ``${NAME}`` is replaced by the value of
variable ``NAME``, ``${NAME:-default}`` by its value or by ``default`` when the
variable is unset or resolves to an empty string, and ``$$`` by a literal
``$``.  A lone ``$`` that does not start a reference is kept as-is.  Defaults
may themselves contain references (``${A:-${B:-x}}``).

Layers are mappings ``name -> value`` passed as a sequence in precedence order:
the first layer that defines a name wins.  Values are templates too, so a value
may reference other variables; a variable that (directly or indirectly) refers
to itself raises :class:`CycleError`.

Everything is validated before use: argument types, layer records (keys must be
valid variable names, values must be strings) and template syntax.  Invalid
input raises a subclass of :class:`EnvResolveError`, which is a
:class:`ValueError`; wrong Python types raise :class:`TypeError`.  Results are
deterministic: name collections are returned sorted.  The module depends only on
the standard library and never reads ``os.environ``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "CycleError",
    "EnvResolveError",
    "MissingKeyError",
    "ReferenceDepthError",
    "Resolution",
    "TemplateSyntaxError",
    "missing_keys",
    "referenced_names",
    "resolve",
    "resolve_template",
]

MAX_NESTING = 32
"""Maximum nesting of ``${...}`` inside a template (defaults included)."""

MAX_REFERENCE_DEPTH = 64
"""Maximum number of variables expanded one inside another."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for invalid templates, layers and resolution failures."""


class TemplateSyntaxError(EnvResolveError):
    """A template or layer value is not well formed.

    ``position`` is the 0-based offset of the problem in the text being parsed.
    """

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


class MissingKeyError(EnvResolveError):
    """A variable without a default is not defined in any layer.

    ``key`` is the variable name and ``chain`` the variables being expanded
    when it was needed, outermost first (empty for a top-level reference).
    """

    def __init__(self, key: str, chain: tuple[str, ...]) -> None:
        via = f" (referenced via {' -> '.join(chain)})" if chain else ""
        super().__init__(f"missing environment variable {key!r}{via}")
        self.key = key
        self.chain = chain


class CycleError(EnvResolveError):
    """A variable refers to itself, directly or through other variables.

    ``cycle`` lists the variables from the first occurrence of the repeated
    name back to itself, e.g. ``("A", "B", "A")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__(f"cyclic environment variable reference: {' -> '.join(cycle)}")
        self.cycle = cycle


class ReferenceDepthError(EnvResolveError):
    """Variables expand one inside another more than :data:`MAX_REFERENCE_DEPTH` deep."""

    def __init__(self, chain: tuple[str, ...]) -> None:
        super().__init__(
            f"environment variable references nested deeper than {MAX_REFERENCE_DEPTH}"
            f": {' -> '.join(chain)}"
        )
        self.chain = chain


@dataclass(frozen=True)
class Resolution:
    """Outcome of :func:`resolve`.

    ``value`` is the expanded text; ``used`` is the sorted, de-duplicated tuple
    of variable names whose values from a layer contributed to it.
    """

    value: str
    used: tuple[str, ...]


@dataclass(frozen=True)
class _Literal:
    text: str


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Literal | _Ref, ...] | None


_Part = _Literal | _Ref


def _parse(text: str, pos: int, depth: int, in_default: bool) -> tuple[list[_Part], int]:
    """Parse parts starting at ``pos``; inside a default, stop before the closing ``}``."""
    parts: list[_Part] = []
    buf: list[str] = []
    n = len(text)
    while pos < n:
        ch = text[pos]
        if in_default and ch == "}":
            break
        if ch == "$" and pos + 1 < n:
            nxt = text[pos + 1]
            if nxt == "$":
                buf.append("$")
                pos += 2
                continue
            if nxt == "{":
                if depth >= MAX_NESTING:
                    raise TemplateSyntaxError("references nested too deeply", pos)
                if buf:
                    parts.append(_Literal("".join(buf)))
                    buf = []
                ref, pos = _parse_reference(text, pos + 2, depth + 1)
                parts.append(ref)
                continue
        buf.append(ch)
        pos += 1
    if in_default and pos >= n:
        raise TemplateSyntaxError("unterminated '${' reference", n)
    if buf:
        parts.append(_Literal("".join(buf)))
    return parts, pos


def _parse_reference(text: str, pos: int, depth: int) -> tuple[_Ref, int]:
    """Parse ``NAME}`` or ``NAME:-default}``; ``pos`` is just after ``${``."""
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise TemplateSyntaxError("expected a variable name after '${'", pos)
    name = match.group()
    pos = match.end()
    if text.startswith("}", pos):
        return _Ref(name, None), pos + 1
    if text.startswith(":-", pos):
        default, end = _parse(text, pos + 2, depth, True)
        if end >= len(text) or text[end] != "}":
            raise TemplateSyntaxError("unterminated '${' reference", len(text))
        return _Ref(name, tuple(default)), end + 1
    raise TemplateSyntaxError(f"expected '}}' or ':-' after variable {name!r}", pos)


def _parse_template(text: str) -> tuple[_Part, ...]:
    parts, _ = _parse(text, 0, 0, False)
    return tuple(parts)


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{what} must be a str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvResolveError(f"{what} {name!r} is not a valid variable name")
    return name


def _check_template(template: object) -> str:
    if not isinstance(template, str):
        raise TypeError(f"template must be a str, not {type(template).__name__}")
    return template


def _check_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, not {type(layers).__name__}")
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            _check_name(key, f"layer {index} key")
            if not isinstance(value, str):
                raise TypeError(
                    f"layer {index} value for {key!r} must be a str, not {type(value).__name__}"
                )
            try:
                _parse_template(value)
            except TemplateSyntaxError as exc:
                raise TemplateSyntaxError(f"invalid value for {key!r}: {exc}", exc.position) from None
        checked.append(layer)
    return tuple(checked)


def _lookup(name: str, layers: tuple[Mapping[str, str], ...]) -> str | None:
    for layer in layers:
        if name in layer:
            return layer[name]
    return None


class _Resolver:
    def __init__(self, layers: tuple[Mapping[str, str], ...]) -> None:
        self.layers = layers
        self.used: set[str] = set()

    def parts(self, parts: tuple[_Part, ...], chain: tuple[str, ...]) -> str:
        out: list[str] = []
        for part in parts:
            if isinstance(part, _Literal):
                out.append(part.text)
            else:
                out.append(self.reference(part, chain))
        return "".join(out)

    def reference(self, ref: _Ref, chain: tuple[str, ...]) -> str:
        value = _lookup(ref.name, self.layers)
        if value is not None:
            resolved = self.expand_value(ref.name, value, chain)
            if ref.default is None or resolved != "":
                self.used.add(ref.name)
                return resolved
        if ref.default is not None:
            return self.parts(ref.default, chain)
        raise MissingKeyError(ref.name, chain)

    def expand_value(self, name: str, value: str, chain: tuple[str, ...]) -> str:
        if name in chain:
            raise CycleError((*chain[chain.index(name) :], name))
        if len(chain) >= MAX_REFERENCE_DEPTH:
            raise ReferenceDepthError((*chain, name))
        try:
            parts = _parse_template(value)
        except TemplateSyntaxError as exc:
            raise TemplateSyntaxError(f"invalid value for {name!r}: {exc}", exc.position) from None
        return self.parts(parts, (*chain, name))


def resolve(template: str, layers: Sequence[Mapping[str, str]]) -> Resolution:
    """Expand ``template`` against ``layers`` and report the variables used.

    Raises :class:`TypeError` for wrong argument or record types,
    :class:`EnvResolveError` (a ``ValueError``) for malformed names or syntax,
    :class:`MissingKeyError` for an undefined variable without a default,
    :class:`CycleError` for self-referencing variables and
    :class:`ReferenceDepthError` for overly deep expansion.
    """
    text = _check_template(template)
    checked = _check_layers(layers)
    resolver = _Resolver(checked)
    value = resolver.parts(_parse_template(text), ())
    return Resolution(value=value, used=tuple(sorted(resolver.used)))


def resolve_template(template: str, layers: Sequence[Mapping[str, str]]) -> str:
    """Return the expanded text of ``template``; see :func:`resolve`."""
    return resolve(template, layers).value


def referenced_names(template: str) -> tuple[str, ...]:
    """Return the sorted, unique variable names mentioned anywhere in ``template``.

    Names inside defaults are included.  No layers are consulted.
    """
    text = _check_template(template)
    names: set[str] = set()

    def walk(parts: tuple[_Part, ...]) -> None:
        for part in parts:
            if isinstance(part, _Ref):
                names.add(part.name)
                if part.default is not None:
                    walk(part.default)

    walk(_parse_template(text))
    return tuple(sorted(names))


def missing_keys(template: str, layers: Sequence[Mapping[str, str]]) -> tuple[str, ...]:
    """Return the sorted names that would make :func:`resolve` fail with a missing key.

    The walk follows the template the way resolution does: a variable without
    a default that no layer defines is reported; defaults are followed only
    when the variable is undefined or empty; values of defined variables are
    followed as templates (each visited once, so cycles are not reported here).
    """
    text = _check_template(template)
    checked = _check_layers(layers)
    missing: set[str] = set()
    visited: set[str] = set()

    def walk(parts: tuple[_Part, ...]) -> None:
        for part in parts:
            if isinstance(part, _Literal):
                continue
            value = _lookup(part.name, checked)
            if value is None:
                if part.default is None:
                    missing.add(part.name)
                else:
                    walk(part.default)
                continue
            if part.name not in visited:
                visited.add(part.name)
                walk(_parse_template(value))
            if part.default is not None and value == "":
                walk(part.default)

    walk(_parse_template(text))
    return tuple(sorted(missing))
