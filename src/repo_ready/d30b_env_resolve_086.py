"""Resolve layered environment variable templates with ``${VAR:-default}`` syntax.

``resolve_env(templates, environ=None, strict=True)`` takes a mapping of
variable names to template strings and expands every template. A reference
``${NAME}`` or ``${NAME:-default}`` is looked up in this order:

1. the template layer (another entry of ``templates``), resolved recursively;
2. ``environ``;
3. the default after ``:-``, when one is given.

As in POSIX shells, ``:-`` also falls back to the default when the looked-up
value is the empty string. A default may itself contain references. A name
that is referenced but cannot be found and has no default is a *missing key*:
in strict mode it raises ``EnvMissingError`` listing every such key, otherwise
it expands to ``""`` and is reported in ``ResolvedEnv.missing``. A template
that depends on itself, directly or through other layers, raises
``EnvCycleError`` with the cycle spelled out.

Results are deterministic: values and missing keys are sorted by name. Only
the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "MAX_DEPTH",
    "EnvCycleError",
    "EnvMissingError",
    "EnvTemplateError",
    "EnvSyntaxError",
    "MissingKey",
    "ResolvedEnv",
    "resolve_env",
]

# Longest chain of nested layer lookups, and deepest nesting of ${...} defaults.
MAX_DEPTH = 100

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvTemplateError(ValueError):
    """Base class for every error raised while resolving templates."""


class EnvSyntaxError(EnvTemplateError):
    """A template is malformed, or a variable name is invalid."""


class EnvCycleError(EnvTemplateError):
    """A template depends on itself. ``cycle`` lists the names, first == last."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("circular reference: " + " -> ".join(cycle))


class EnvMissingError(EnvTemplateError):
    """Strict resolution found referenced names that are unset and have no default."""

    def __init__(self, missing: tuple[MissingKey, ...]) -> None:
        self.missing = missing
        names = ", ".join(item.name for item in missing)
        super().__init__(f"missing environment keys: {names}")


@dataclass(frozen=True)
class MissingKey:
    """A referenced name that could not be found. ``referenced_by`` is sorted."""

    name: str
    referenced_by: tuple[str, ...]


@dataclass(frozen=True)
class ResolvedEnv:
    """Expanded templates. ``values`` holds ``(name, value)`` pairs sorted by name."""

    values: tuple[tuple[str, str], ...]
    missing: tuple[MissingKey, ...]

    def as_dict(self) -> dict[str, str]:
        """Return the expanded values as a new dict, in sorted key order."""
        return dict(self.values)


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Segment, ...] | None


# A parsed template is a sequence of literal strings and references.
_Segment = str | _Ref


@dataclass
class _Context:
    parsed: dict[str, tuple[_Segment, ...]]
    environ: Mapping[str, str]
    strict: bool
    done: dict[str, str]
    stack: list[str]
    missing: dict[str, set[str]]


def _check_name(name: object) -> str:
    if not isinstance(name, str):
        raise TypeError(f"variable name must be str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvSyntaxError(f"invalid variable name: {name!r}")
    return name


def _parse(text: str, pos: int, nested: bool, depth: int) -> tuple[tuple[_Segment, ...], int]:
    """Parse literal text and references from ``pos``.

    At top level a stray ``}`` is literal. Inside a default, ``}`` ends the
    segment list and is returned as the position to continue from.
    """
    segments: list[_Segment] = []
    buf: list[str] = []
    while pos < len(text):
        ch = text[pos]
        if nested and ch == "}":
            break
        if ch == "$" and text.startswith("${", pos):
            if buf:
                segments.append("".join(buf))
                buf = []
            ref, pos = _parse_ref(text, pos + 2, depth + 1)
            segments.append(ref)
            continue
        buf.append(ch)
        pos += 1
    if nested and pos >= len(text):
        raise EnvSyntaxError("unterminated '${' reference")
    if buf:
        segments.append("".join(buf))
    return tuple(segments), pos


def _parse_ref(text: str, pos: int, depth: int) -> tuple[_Ref, int]:
    if depth > MAX_DEPTH:
        raise EnvSyntaxError(f"references nested deeper than {MAX_DEPTH}")
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise EnvSyntaxError(f"invalid variable name at offset {pos}")
    name = match.group()
    pos = match.end()
    if text.startswith("}", pos):
        return _Ref(name, None), pos + 1
    if text.startswith(":-", pos):
        default, end = _parse(text, pos + 2, nested=True, depth=depth)
        return _Ref(name, default), end + 1
    raise EnvSyntaxError(f"expected '}}' or ':-' after {name!r} at offset {pos}")


def _expand(segments: tuple[_Segment, ...], referrer: str, ctx: _Context) -> str:
    parts: list[str] = []
    for seg in segments:
        if isinstance(seg, str):
            parts.append(seg)
        else:
            parts.append(_lookup(seg, referrer, ctx))
    return "".join(parts)


def _lookup(ref: _Ref, referrer: str, ctx: _Context) -> str:
    if ref.name in ctx.parsed:
        value: str | None = _resolve_layer(ref.name, ctx)
    else:
        value = ctx.environ.get(ref.name)

    if value == "" and ref.default is not None:
        value = None  # ':-' also replaces an empty value
    if value is not None:
        return value
    if ref.default is not None:
        return _expand(ref.default, referrer, ctx)

    ctx.missing.setdefault(ref.name, set()).add(referrer)
    return ""


def _resolve_layer(name: str, ctx: _Context) -> str:
    if name in ctx.done:
        return ctx.done[name]
    if name in ctx.stack:
        cycle = tuple(ctx.stack[ctx.stack.index(name) :]) + (name,)
        raise EnvCycleError(cycle)
    if len(ctx.stack) >= MAX_DEPTH:
        raise EnvTemplateError(f"layers nested deeper than {MAX_DEPTH} at {name!r}")

    ctx.stack.append(name)
    try:
        value = _expand(ctx.parsed[name], name, ctx)
    finally:
        ctx.stack.pop()
    ctx.done[name] = value
    return value


def resolve_env(
    templates: Mapping[str, str],
    environ: Mapping[str, str] | None = None,
    *,
    strict: bool = True,
) -> ResolvedEnv:
    """Expand every template in ``templates``.

    ``templates`` maps variable names to template strings. ``environ`` maps
    names to fallback values and defaults to empty. With ``strict=True`` any
    missing key raises ``EnvMissingError``; with ``strict=False`` it expands to
    ``""`` and is listed in ``ResolvedEnv.missing``.

    Raises ``TypeError`` for arguments of the wrong type, ``EnvSyntaxError`` for
    malformed templates or names, ``EnvCycleError`` for circular references,
    and ``EnvMissingError`` for missing keys in strict mode.
    """
    if not isinstance(templates, Mapping):
        raise TypeError(f"templates must be a mapping, not {type(templates).__name__}")
    if environ is None:
        environ = {}
    elif not isinstance(environ, Mapping):
        raise TypeError(f"environ must be a mapping or None, not {type(environ).__name__}")
    if not isinstance(strict, bool):
        raise TypeError(f"strict must be bool, not {type(strict).__name__}")

    parsed: dict[str, tuple[_Segment, ...]] = {}
    for name in templates:
        _check_name(name)
    for name in sorted(templates):
        text = templates[name]
        if not isinstance(text, str):
            raise TypeError(f"template for {name!r} must be str, not {type(text).__name__}")
        parsed[name], _ = _parse(text, 0, nested=False, depth=0)

    for key, value in environ.items():
        if not isinstance(key, str):
            raise TypeError(f"environ key must be str, not {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"environ value for {key!r} must be str, not {type(value).__name__}")

    ctx = _Context(parsed=parsed, environ=environ, strict=strict, done={}, stack=[], missing={})
    for name in sorted(parsed):
        _resolve_layer(name, ctx)

    missing = tuple(
        MissingKey(name=name, referenced_by=tuple(sorted(ctx.missing[name])))
        for name in sorted(ctx.missing)
    )
    if strict and missing:
        raise EnvMissingError(missing)

    values = tuple((name, ctx.done[name]) for name in sorted(parsed))
    return ResolvedEnv(values=values, missing=missing)
