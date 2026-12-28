"""Resolve layered environment variable templates.

Supported syntax (values are plain strings):

- ``${NAME}``           required reference; :class:`MissingKeyError` if absent.
- ``${NAME:-default}``  reference with a fallback used when ``NAME`` is absent
  or empty.  The default may itself contain references.
- Anything else, including ``$NAME`` and ``$$``, is literal text.

Layering: a value found in ``env`` is itself treated as a template and is
resolved recursively, so ``A=${B}`` and ``B=x`` resolves ``${A}`` to ``x``.
Reference cycles raise :class:`CycleError` with the offending chain.

The module is pure: it never reads ``os.environ`` or any file, and output is
deterministic for a given template and mapping.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "CycleError",
    "EnvResolveError",
    "MAX_DEPTH",
    "MissingKeyError",
    "Reference",
    "Segment",
    "TemplateSyntaxError",
    "parse_template",
    "referenced_names",
    "resolve_env",
]

MAX_DEPTH = 64

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_OPEN = "${"


class EnvResolveError(Exception):
    """Base class for all errors raised by this module."""


class TemplateSyntaxError(EnvResolveError, ValueError):
    """The template is malformed (unclosed reference, bad name, bad operator)."""


class MissingKeyError(EnvResolveError, LookupError):
    """A required reference has no value in the environment.

    ``key`` is the missing name and ``chain`` the reference path that led to it,
    outermost first (``chain`` ends with ``key``).
    """

    def __init__(self, key: str, chain: tuple[str, ...]) -> None:
        self.key = key
        self.chain = chain
        path = " -> ".join(chain) if chain else key
        super().__init__(f"missing required key {key!r} (reference path: {path})")


class CycleError(EnvResolveError):
    """References form a cycle. ``cycle`` lists the names, first == last."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("reference cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class Reference:
    """A ``${NAME}`` or ``${NAME:-default}`` reference.

    ``default`` is ``None`` for required references, otherwise the parsed
    default segments (possibly empty for ``${NAME:-}``).
    """

    name: str
    default: tuple["Segment", ...] | None = None


Segment = str | Reference


def _find_close(template: str, start: int) -> int:
    """Return index of the ``}`` closing a reference whose body starts at ``start``."""
    depth = 1
    i = start
    n = len(template)
    while i < n:
        if template.startswith(_OPEN, i):
            depth += 1
            i += 2
            continue
        if template[i] == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def parse_template(template: str) -> tuple[Segment, ...]:
    """Split ``template`` into literal strings and :class:`Reference` objects."""
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    segments: list[Segment] = []
    literal: list[str] = []
    i = 0
    n = len(template)
    while i < n:
        if not template.startswith(_OPEN, i):
            literal.append(template[i])
            i += 1
            continue
        end = _find_close(template, i + len(_OPEN))
        if end < 0:
            raise TemplateSyntaxError(f"unclosed reference at offset {i}")
        body = template[i + len(_OPEN) : end]
        match = _NAME_RE.match(body)
        if match is None:
            raise TemplateSyntaxError(f"invalid variable name at offset {i}: {body!r}")
        name = match.group(0)
        rest = body[len(name) :]
        if literal:
            segments.append("".join(literal))
            literal = []
        if rest == "":
            segments.append(Reference(name))
        elif rest.startswith(":-"):
            segments.append(Reference(name, parse_template(rest[2:])))
        else:
            raise TemplateSyntaxError(
                f"unsupported operator in reference at offset {i}: {rest!r}"
            )
        i = end + 1
    if literal:
        segments.append("".join(literal))
    return tuple(segments)


def referenced_names(template: str) -> tuple[str, ...]:
    """Return the sorted, de-duplicated names referenced anywhere in ``template``."""
    names: set[str] = set()

    def walk(segments: tuple[Segment, ...]) -> None:
        for seg in segments:
            if isinstance(seg, Reference):
                names.add(seg.name)
                if seg.default is not None:
                    walk(seg.default)

    walk(parse_template(template))
    return tuple(sorted(names))


def _validate_env(env: Mapping[str, str]) -> None:
    if not isinstance(env, Mapping):
        raise TypeError(f"env must be a Mapping, not {type(env).__name__}")
    for key, value in env.items():
        if not isinstance(key, str):
            raise TypeError(f"env keys must be str, not {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(
                f"env value for {key!r} must be str, not {type(value).__name__}"
            )


def _render(
    segments: tuple[Segment, ...], env: Mapping[str, str], chain: tuple[str, ...]
) -> str:
    out: list[str] = []
    for seg in segments:
        if isinstance(seg, str):
            out.append(seg)
        else:
            out.append(_lookup(seg, env, chain))
    return "".join(out)


def _lookup(ref: Reference, env: Mapping[str, str], chain: tuple[str, ...]) -> str:
    if ref.name in chain:
        raise CycleError(chain[chain.index(ref.name) :] + (ref.name,))
    if len(chain) >= MAX_DEPTH:
        raise EnvResolveError(
            f"reference chain deeper than {MAX_DEPTH}: " + " -> ".join(chain)
        )
    inner = chain + (ref.name,)
    value = env.get(ref.name)
    if value:
        return _render(parse_template(value), env, inner)
    if ref.default is not None:
        return _render(ref.default, env, inner)
    if value is None:
        raise MissingKeyError(ref.name, inner)
    return ""


def resolve_env(template: str, env: Mapping[str, str]) -> str:
    """Resolve ``template`` against ``env`` and return the resulting string.

    Raises :class:`TypeError` for non-``str`` template or non-``str`` mapping
    entries, :class:`TemplateSyntaxError` for malformed templates,
    :class:`MissingKeyError` for unresolved required references and
    :class:`CycleError` for circular references.
    """
    _validate_env(env)
    return _render(parse_template(template), env, ())
