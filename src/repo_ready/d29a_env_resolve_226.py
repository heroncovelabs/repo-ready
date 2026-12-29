"""Resolve layered environment variable templates (variant d29a-226).

Templates use two reference forms:

- ``${NAME}``: the value of ``NAME``; missing names are diagnosed.
- ``${NAME:-default}``: the value of ``NAME`` when it is set and non-empty,
  otherwise ``default``.  The default may itself contain references, which
  are only expanded when the default is used.

Anything else, including a bare ``$`` not followed by ``{``, is literal text.

Two layers are involved.  ``templates`` (the overrides) are expanded
recursively: a template may reference other template keys.  ``env`` is the
base layer of plain literal values (for example ``os.environ``); its values are
never expanded.  A name found in ``templates`` takes precedence over ``env``.

Cycles among templates raise :class:`EnvCycleError` naming the reference
chain, and unresolved references without a default are collected and raised
together as :class:`EnvMissingKeyError`.  Error messages name variables and
positions only, never values, so secrets are not echoed.

Input is validated up front: mappings must be ``Mapping`` instances with
``str`` keys and values, and template keys must be valid variable names.
Wrong types raise ``TypeError``; wrong contents raise ``ValueError`` subclasses.
Results are sorted by name, so identical inputs always give an identical
:class:`ResolvedEnv`.  The module uses only the standard library.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "MAX_DEPTH",
    "EnvCycleError",
    "EnvDepthError",
    "EnvMissingKeyError",
    "EnvResolveError",
    "EnvTemplateError",
    "ResolvedEnv",
    "expand_template",
    "resolve_env",
]

#: Maximum nesting of template and default expansions before ``EnvDepthError``.
MAX_DEPTH = 64

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for resolution failures caused by the input contents."""


class EnvTemplateError(EnvResolveError):
    """A template is malformed: bad name, unterminated reference, or bad syntax."""


class EnvCycleError(EnvResolveError):
    """Templates reference each other in a loop.

    ``chain`` lists the template keys from the first reference to the repeated one.
    """

    def __init__(self, chain: tuple[str, ...]) -> None:
        self.chain = chain
        super().__init__("reference cycle: " + " -> ".join(chain))


class EnvMissingKeyError(EnvResolveError):
    """One or more references have no value and no default.

    ``missing`` is a sorted tuple of ``(where, name)`` pairs, where ``where`` is
    the template key (or ``"<template>"`` for :func:`expand_template`) that
    contains the unresolved reference.
    """

    def __init__(self, missing: tuple[tuple[str, str], ...]) -> None:
        self.missing = missing
        described = ", ".join(f"{name!r} (in {where!r})" for where, name in missing)
        super().__init__("unresolved variables: " + described)


class EnvDepthError(EnvResolveError):
    """Expansion nesting exceeded :data:`MAX_DEPTH`."""


@dataclass(frozen=True)
class ResolvedEnv:
    """Fully expanded template values, sorted by name.

    ``values`` is a tuple of ``(name, value)`` pairs with unique, sorted names.
    """

    values: tuple[tuple[str, str], ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.values, tuple):
            raise TypeError("values must be a tuple of (name, value) pairs")
        names: list[str] = []
        for pair in self.values:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TypeError("each value must be a (name, value) pair")
            name, value = pair
            if not isinstance(name, str) or not isinstance(value, str):
                raise TypeError("names and values must be str")
            if not _NAME_RE.fullmatch(name):
                raise ValueError(f"invalid variable name at position {len(names)}")
            names.append(name)
        if names != sorted(set(names)):
            raise ValueError("values must have unique names in sorted order")

    def as_dict(self) -> dict[str, str]:
        """Return a new ``dict`` copy of the resolved values."""
        return dict(self.values)


@dataclass(frozen=True)
class _Ref:
    name: str
    default: str | None


_Segment = str | _Ref


def _parse(text: str) -> tuple[_Segment, ...]:
    """Split ``text`` into literal strings and ``_Ref`` references."""
    segments: list[_Segment] = []
    literal: list[str] = []
    pos = 0
    length = len(text)
    while pos < length:
        if text.startswith("${", pos):
            match = _NAME_RE.match(text, pos + 2)
            if match is None:
                raise EnvTemplateError(f"invalid variable name at offset {pos}")
            name = match.group()
            end = match.end()
            default: str | None = None
            if end < length and text[end] == "}":
                pos = end + 1
            elif text.startswith(":-", end):
                close = _find_close(text, end + 2, pos)
                default = text[end + 2 : close]
                pos = close + 1
            else:
                raise EnvTemplateError(f"expected '}}' or ':-' after name at offset {pos}")
            if literal:
                segments.append("".join(literal))
                literal = []
            segments.append(_Ref(name, default))
        else:
            literal.append(text[pos])
            pos += 1
    if literal:
        segments.append("".join(literal))
    return tuple(segments)


def _find_close(text: str, start: int, opened_at: int) -> int:
    """Return the index of the ``}`` closing a reference whose default starts at ``start``."""
    depth = 0
    pos = start
    length = len(text)
    while pos < length:
        if text.startswith("${", pos):
            depth += 1
            pos += 2
            continue
        if text[pos] == "}":
            if depth == 0:
                return pos
            depth -= 1
        pos += 1
    raise EnvTemplateError(f"unterminated reference at offset {opened_at}")


@dataclass
class _Context:
    templates: Mapping[str, str]
    env: Mapping[str, str]
    memo: dict[str, tuple[str, tuple[str, ...]]] = field(default_factory=dict)
    # Names of unresolved references seen so far, in encounter order.
    pending: list[str] = field(default_factory=list)


def _expand(text: str, ctx: _Context, stack: tuple[str, ...], depth: int) -> str:
    if depth > MAX_DEPTH:
        raise EnvDepthError(f"expansion deeper than {MAX_DEPTH} levels")
    parts: list[str] = []
    for segment in _parse(text):
        if isinstance(segment, str):
            parts.append(segment)
        else:
            parts.append(_lookup(segment, ctx, stack, depth))
    return "".join(parts)


def _lookup(ref: _Ref, ctx: _Context, stack: tuple[str, ...], depth: int) -> str:
    name = ref.name
    if name in ctx.templates:
        if name in stack:
            raise EnvCycleError((*stack, name)[stack.index(name) :])
        value = _expand_key(name, ctx, stack, depth)
    elif name in ctx.env:
        value = ctx.env[name]
    else:
        value = None
    if ref.default is not None and not value:
        return _expand(ref.default, ctx, stack, depth + 1)
    if value is None:
        ctx.pending.append(name)
        return ""
    return value


def _expand_key(name: str, ctx: _Context, stack: tuple[str, ...], depth: int) -> str:
    """Expand template ``name``, reusing memoized results with their missing names."""
    cached = ctx.memo.get(name)
    if cached is not None:
        value, missing = cached
        ctx.pending.extend(missing)
        return value
    start = len(ctx.pending)
    value = _expand(ctx.templates[name], ctx, (*stack, name), depth + 1)
    ctx.memo[name] = (value, tuple(ctx.pending[start:]))
    return value


def _check_mapping(obj: object, label: str, *, names: bool) -> Mapping[str, str]:
    if not isinstance(obj, Mapping):
        raise TypeError(f"{label} must be a Mapping, not {type(obj).__name__}")
    for index, (key, value) in enumerate(obj.items()):
        if not isinstance(key, str):
            raise TypeError(f"{label} keys must be str, not {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"{label} values must be str, not {type(value).__name__}")
        if names and not _NAME_RE.fullmatch(key):
            raise ValueError(f"{label} key at position {index} is not a valid variable name")
    return obj


def _check_env(env: object) -> Mapping[str, str]:
    if env is None:
        return {}
    return _check_mapping(env, "env", names=False)


def resolve_env(
    templates: Mapping[str, str],
    env: Mapping[str, str] | None = None,
) -> ResolvedEnv:
    """Expand every template value and return the results sorted by key.

    ``templates`` maps variable names to template strings.  ``env`` (optional,
    ``None`` means empty) is the literal base layer used for references that
    are not template keys.

    Raises ``TypeError`` for wrong argument types, ``EnvTemplateError`` for
    malformed templates, ``EnvCycleError`` for reference cycles,
    ``EnvMissingKeyError`` when references lack values and defaults, and
    ``EnvDepthError`` when nesting exceeds :data:`MAX_DEPTH`.
    """
    checked = _check_mapping(templates, "templates", names=True)
    ctx = _Context(templates=checked, env=_check_env(env))
    results: list[tuple[str, str]] = []
    missing: list[tuple[str, str]] = []
    for key in sorted(checked):
        start = len(ctx.pending)
        value = _expand_key(key, ctx, (), 0)
        results.append((key, value))
        missing.extend((key, name) for name in ctx.pending[start:])
    if missing:
        raise EnvMissingKeyError(tuple(sorted(set(missing))))
    return ResolvedEnv(tuple(results))


def expand_template(
    text: str,
    env: Mapping[str, str] | None = None,
    *,
    templates: Mapping[str, str] | None = None,
) -> str:
    """Expand a single template string against ``templates`` and ``env``.

    Lookups follow the same rules as :func:`resolve_env`.  Unresolved
    references raise :class:`EnvMissingKeyError` with ``"<template>"`` as the
    location.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    checked = _check_mapping(templates, "templates", names=True) if templates is not None else {}
    ctx = _Context(templates=checked, env=_check_env(env))
    result = _expand(text, ctx, (), 0)
    if ctx.pending:
        missing = tuple(sorted({("<template>", name) for name in ctx.pending}))
        raise EnvMissingKeyError(missing)
    return result
