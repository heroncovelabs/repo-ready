"""Resolve layered environment variable templates.

Templates use the POSIX-style forms ``${VAR}`` and ``${VAR:-default}``.  A
``$`` that is not followed by ``{`` is literal, and a ``}`` outside a default
is literal.  Defaults may nest further references, for example
``${A:-${B:-x}}``.

``layers`` is a sequence of mappings from variable name to template.  The
layers form one namespace: when a name appears in several layers, the first
layer (lowest index) wins.  A reference resolves against that namespace and
expands recursively.  ``${VAR:-default}`` uses ``default`` when ``VAR`` is
unset or expands to the empty string.

Errors are all subclasses of ``EnvResolveError`` (a ``ValueError``):

- ``TemplateSyntaxError`` for malformed templates, with the offending position;
- ``CycleError`` when a name refers back to itself, with the cycle as a chain;
- ``MissingKeyError`` for an unset variable without a default, with the
  reference chain that reached it.

Wrong argument types raise ``TypeError``.  Every record of every layer is
validated and parsed, even records that the requested result does not use.
Results are deterministic: ``resolve_all`` sorts by name.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "CycleError",
    "EnvResolveError",
    "EnvValue",
    "Literal",
    "MAX_CHAIN",
    "MAX_NESTING",
    "MissingKeyError",
    "Reference",
    "Segment",
    "TemplateSyntaxError",
    "parse_template",
    "resolve_all",
    "resolve_template",
    "resolve_value",
]

MAX_NESTING = 32
"""Maximum depth of nested ``${...:-...}`` defaults in one template."""

MAX_CHAIN = 256
"""Maximum number of names expanded in one chain of references."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for every error raised by this module."""


class TemplateSyntaxError(EnvResolveError):
    """A template or a layer record is malformed."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


class CycleError(EnvResolveError):
    """A variable refers back to a variable that is still being expanded."""

    def __init__(self, chain: tuple[str, ...]) -> None:
        super().__init__("cyclic reference: " + " -> ".join(chain))
        self.chain = chain


class MissingKeyError(EnvResolveError):
    """A variable is unset and its reference has no default."""

    def __init__(self, key: str, chain: tuple[str, ...]) -> None:
        via = f" (referenced via {' -> '.join(chain)})" if chain else ""
        super().__init__(f"missing environment key {key!r}{via}")
        self.key = key
        self.chain = chain


@dataclass(frozen=True)
class Literal:
    """Plain text copied unchanged into the output."""

    text: str


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when the reference has no ``:-`` part, and is the
    parsed default segments otherwise (possibly empty for ``${name:-}``).
    """

    name: str
    default: tuple[Segment, ...] | None


Segment = Union[Literal, Reference]


@dataclass(frozen=True)
class EnvValue:
    """One resolved variable."""

    name: str
    value: str


def _check_str(value: object, what: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, not {type(value).__name__}")


def _check_name(name: object) -> str:
    _check_str(name, "variable name")
    assert isinstance(name, str)
    if _NAME_RE.fullmatch(name) is None:
        raise EnvResolveError(f"invalid variable name {name!r}")
    return name


def parse_template(template: str) -> tuple[Segment, ...]:
    """Split ``template`` into literal and reference segments.

    Raises ``TemplateSyntaxError`` for an unterminated ``${``, an invalid name,
    a name followed by something other than ``}`` or ``:-``, an unterminated
    default, or nesting deeper than ``MAX_NESTING``.
    """
    _check_str(template, "template")
    segments, _ = _parse(template, 0, nested=False, depth=0)
    return segments


def _parse(
    text: str, pos: int, nested: bool, depth: int
) -> tuple[tuple[Segment, ...], int]:
    segments: list[Segment] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            segments.append(Literal("".join(buf)))
            buf.clear()

    while pos < len(text):
        ch = text[pos]
        if nested and ch == "}":
            flush()
            return tuple(segments), pos + 1
        if ch == "$" and text.startswith("{", pos + 1):
            flush()
            ref, pos = _parse_reference(text, pos + 2, depth)
            segments.append(ref)
            continue
        buf.append(ch)
        pos += 1

    if nested:
        raise TemplateSyntaxError("unterminated default, expected '}'", pos)
    flush()
    return tuple(segments), pos


def _parse_reference(text: str, pos: int, depth: int) -> tuple[Reference, int]:
    if depth >= MAX_NESTING:
        raise TemplateSyntaxError(f"nesting deeper than {MAX_NESTING}", pos)
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise TemplateSyntaxError("invalid variable name in reference", pos)
    name = match.group()
    pos = match.end()
    if text.startswith("}", pos):
        return Reference(name, None), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse(text, pos + 2, nested=True, depth=depth + 1)
        return Reference(name, default), pos
    raise TemplateSyntaxError("expected '}' or ':-' after variable name", pos)


@dataclass
class _Context:
    parsed: dict[str, tuple[Segment, ...]]
    cache: dict[str, str]
    stack: list[str]


def _build_context(layers: object) -> _Context:
    if not isinstance(layers, Sequence) or isinstance(layers, (str, bytes)):
        raise TypeError(
            f"layers must be a sequence of mappings, not {type(layers).__name__}"
        )
    parsed: dict[str, tuple[Segment, ...]] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
        for key, template in layer.items():
            name = _check_name(key)
            _check_str(template, f"template for {name!r}")
            if name not in parsed:
                parsed[name] = parse_template(template)
    return _Context(parsed=parsed, cache={}, stack=[])


def _resolve_name(name: str, ctx: _Context) -> str:
    if name in ctx.cache:
        return ctx.cache[name]
    if name in ctx.stack:
        start = ctx.stack.index(name)
        raise CycleError(tuple(ctx.stack[start:]) + (name,))
    if len(ctx.stack) >= MAX_CHAIN:
        raise EnvResolveError(f"reference chain longer than {MAX_CHAIN} names")
    ctx.stack.append(name)
    try:
        value = _expand(ctx.parsed[name], ctx)
    finally:
        ctx.stack.pop()
    ctx.cache[name] = value
    return value


def _expand(segments: tuple[Segment, ...], ctx: _Context) -> str:
    out: list[str] = []
    for segment in segments:
        if isinstance(segment, Literal):
            out.append(segment.text)
            continue
        out.append(_lookup(segment, ctx))
    return "".join(out)


def _lookup(ref: Reference, ctx: _Context) -> str:
    if ref.name in ctx.parsed:
        value = _resolve_name(ref.name, ctx)
        if value == "" and ref.default is not None:
            return _expand(ref.default, ctx)
        return value
    if ref.default is not None:
        return _expand(ref.default, ctx)
    raise MissingKeyError(ref.name, tuple(ctx.stack))


def resolve_template(template: str, layers: Sequence[Mapping[str, str]]) -> str:
    """Expand ``template`` against the namespace formed by ``layers``."""
    _check_str(template, "template")
    ctx = _build_context(layers)
    return _expand(parse_template(template), ctx)


def resolve_value(name: str, layers: Sequence[Mapping[str, str]]) -> str:
    """Return the expanded value of variable ``name``.

    Raises ``MissingKeyError`` if no layer defines ``name``.
    """
    key = _check_name(name)
    ctx = _build_context(layers)
    if key not in ctx.parsed:
        raise MissingKeyError(key, ())
    return _resolve_name(key, ctx)


def resolve_all(
    layers: Sequence[Mapping[str, str]],
    names: Iterable[str] | None = None,
) -> tuple[EnvValue, ...]:
    """Resolve every variable in ``layers``, or only ``names`` when given.

    ``names`` must be ``None`` or a list, tuple, set or frozenset of valid
    names. Duplicates are ignored. The result is sorted by name. Requesting a
    name that no layer defines raises ``MissingKeyError``.
    """
    ctx = _build_context(layers)
    if names is None:
        wanted = sorted(ctx.parsed)
    else:
        if not isinstance(names, (list, tuple, set, frozenset)):
            raise TypeError(
                f"names must be a list, tuple, set or frozenset, not {type(names).__name__}"
            )
        wanted = sorted({_check_name(name) for name in names})
    result: list[EnvValue] = []
    for name in wanted:
        if name not in ctx.parsed:
            raise MissingKeyError(name, ())
        result.append(EnvValue(name, _resolve_name(name, ctx)))
    return tuple(result)
