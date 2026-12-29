"""Resolve layered environment variable templates.

A template is a string that may contain references of the form ``${NAME}``
or ``${NAME:-default}``. A reference is replaced by the value of ``NAME``:

- if ``NAME`` is a key of the template layer, its template is resolved first
  (layering);
- otherwise the base environment supplies the value;
- ``${NAME:-default}`` uses ``default`` (itself a template, expanded lazily)
  when ``NAME`` is unset or empty;
- ``${NAME}`` with no usable value raises ``EnvMissingKeyError``.

A lone ``$`` that is not followed by ``{`` is literal. Anything that starts
``${`` but is not a complete, supported reference raises ``EnvTemplateError``.
A template that reaches itself, directly or indirectly, raises
``EnvCycleError`` carrying the cycle path.

``resolve_env(templates, base)`` resolves every template key and returns a
dict whose keys are sorted. ``resolve_template(text, environ)`` expands one
standalone string. Wrong argument types raise ``TypeError``; invalid names,
syntax, or nesting raise ``EnvTemplateError``. Only the Python standard library
is used, and results and error messages are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "EnvCycleError",
    "EnvMissingKeyError",
    "EnvResolveError",
    "EnvTemplateError",
    "MAX_NESTING",
    "resolve_env",
    "resolve_template",
]

MAX_NESTING = 64
"""Maximum reference depth, both for nested defaults and chained templates."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for every error raised while resolving templates."""


class EnvTemplateError(EnvResolveError):
    """Raised for an invalid name, malformed reference, or excessive nesting."""


class EnvCycleError(EnvResolveError):
    """Raised when a template references itself; ``cycle`` holds the path."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle: tuple[str, ...] = cycle
        super().__init__("template cycle: " + " -> ".join(cycle))


class EnvMissingKeyError(EnvResolveError):
    """Raised when a required reference has no value.

    ``name`` is the missing key; ``referenced_by`` lists the template keys being
    resolved when the reference was reached, outermost first.
    """

    def __init__(self, name: str, referenced_by: tuple[str, ...]) -> None:
        self.name: str = name
        self.referenced_by: tuple[str, ...] = referenced_by
        where = " -> ".join(referenced_by) if referenced_by else "<top level>"
        super().__init__(f"missing key {name!r} referenced from {where}")


@dataclass(frozen=True)
class _Literal:
    text: str


@dataclass(frozen=True)
class _Reference:
    name: str
    default: tuple["_Node", ...] | None


_Node = _Literal | _Reference


@dataclass
class _Context:
    templates: dict[str, tuple[_Node, ...]]
    base: dict[str, str]
    resolved: dict[str, str]


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{what} names must be str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvTemplateError(f"invalid {what} name: {name!r}")
    return name


def _check_mapping(value: object, what: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{what} must be a mapping, not {type(value).__name__}")
    keys = list(value.keys())
    for key in keys:
        _check_name(key, what)
    result: dict[str, str] = {}
    for key in sorted(keys):
        item = value[key]
        if not isinstance(item, str):
            raise TypeError(
                f"{what} value for {key!r} must be str, not {type(item).__name__}"
            )
        result[key] = item
    return result


def _check_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"template must be str, not {type(text).__name__}")
    return text


def _parse(
    text: str, pos: int, depth: int, in_default: bool
) -> tuple[tuple[_Node, ...], int]:
    """Parse ``text`` from ``pos``; inside a default, stop before the closing ``}``."""
    if depth > MAX_NESTING:
        raise EnvTemplateError(f"template nesting exceeds {MAX_NESTING}")
    nodes: list[_Node] = []
    literal: list[str] = []
    length = len(text)
    while pos < length:
        char = text[pos]
        if in_default and char == "}":
            break
        if char == "$" and text.startswith("${", pos):
            if literal:
                nodes.append(_Literal("".join(literal)))
                literal = []
            match = _NAME_RE.match(text, pos + 2)
            if match is None:
                raise EnvTemplateError(f"malformed reference at offset {pos}")
            name = match.group()
            end = match.end()
            default: tuple[_Node, ...] | None
            if end < length and text[end] == "}":
                default = None
                pos = end + 1
            elif text.startswith(":-", end):
                default, pos = _parse(text, end + 2, depth + 1, True)
                if pos >= length:
                    raise EnvTemplateError(
                        f"unterminated reference to {name!r} at offset {match.start() - 2}"
                    )
                pos += 1  # consume the closing brace
            else:
                raise EnvTemplateError(
                    f"malformed reference to {name!r} at offset {pos}"
                )
            nodes.append(_Reference(name, default))
            continue
        literal.append(char)
        pos += 1
    if in_default and pos >= length:
        raise EnvTemplateError("unterminated default in reference")
    if literal:
        nodes.append(_Literal("".join(literal)))
    return tuple(nodes), pos


def _parse_template(text: str) -> tuple[_Node, ...]:
    nodes, _ = _parse(text, 0, 0, False)
    return nodes


def _evaluate(nodes: tuple[_Node, ...], ctx: _Context, chain: tuple[str, ...]) -> str:
    parts: list[str] = []
    for node in nodes:
        if isinstance(node, _Literal):
            parts.append(node.text)
        else:
            parts.append(_evaluate_reference(node, ctx, chain))
    return "".join(parts)


def _evaluate_reference(
    ref: _Reference, ctx: _Context, chain: tuple[str, ...]
) -> str:
    value: str | None
    if ref.name in ctx.templates:
        value = _resolve_key(ref.name, ctx, chain)
    else:
        value = ctx.base.get(ref.name)
    if ref.default is not None and (value is None or value == ""):
        return _evaluate(ref.default, ctx, chain)
    if value is None:
        raise EnvMissingKeyError(ref.name, chain)
    return value


def _resolve_key(name: str, ctx: _Context, chain: tuple[str, ...]) -> str:
    if name in ctx.resolved:
        return ctx.resolved[name]
    if name in chain:
        start = chain.index(name)
        raise EnvCycleError(chain[start:] + (name,))
    if len(chain) >= MAX_NESTING:
        raise EnvTemplateError(f"template nesting exceeds {MAX_NESTING}")
    value = _evaluate(ctx.templates[name], ctx, chain + (name,))
    ctx.resolved[name] = value
    return value


def resolve_env(
    templates: Mapping[str, str], base: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Resolve every template in ``templates`` against ``base``.

    ``base`` defaults to an empty environment when it is ``None``. Returns a dict
    of resolved values whose keys are sorted. Templates are resolved in sorted
    key order, so the first error reported is deterministic.
    """
    template_map = _check_mapping(templates, "templates")
    base_map = {} if base is None else _check_mapping(base, "base environment")
    parsed = {name: _parse_template(text) for name, text in template_map.items()}
    ctx = _Context(templates=parsed, base=base_map, resolved={})
    for name in sorted(parsed):
        _resolve_key(name, ctx, ())
    return {name: ctx.resolved[name] for name in sorted(parsed)}


def resolve_template(text: str, environ: Mapping[str, str] | None = None) -> str:
    """Expand one template string against ``environ`` (``None`` means empty)."""
    template = _check_text(text)
    env = {} if environ is None else _check_mapping(environ, "environment")
    ctx = _Context(templates={}, base=env, resolved={})
    return _evaluate(_parse_template(template), ctx, ())
