"""Resolve layered environment variable templates of the form ``${VAR:-default}``.

Public API
----------
``resolve_env(layers, environ=None)``
    Resolve every key defined by the template ``layers`` and return a ``dict``
    whose keys are sorted.

``list_references(template)``
    Return the sorted, de-duplicated variable names a single template refers to.

Semantics
---------
- ``layers`` is a sequence of mappings ``{NAME: template}``.  When several
  layers define the same name, the *earliest* layer wins.
- ``${NAME}`` is replaced by the resolved value of ``NAME``.
- ``${NAME:-default}`` uses the resolved value of ``NAME`` when it is defined,
  otherwise the (itself expandable) ``default``.  An empty default is allowed.
- ``environ`` is a literal fallback mapping ``{NAME: value}``.  Its values are
  used verbatim (never expanded) and only for names no layer defines.
- A ``$`` that is not followed by ``{`` is literal text.
- Cycles (``A -> B -> A``) raise :class:`EnvCycleError` with the cycle path.
- A reference that is neither defined, present in ``environ`` nor given a
  default raises :class:`EnvMissingError` naming the variable and the chain of
  names that led to it.

Everything is pure standard library code; nothing is read from the process
environment unless the caller passes it in explicitly.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "EnvResolveError",
    "EnvTemplateError",
    "EnvCycleError",
    "EnvMissingError",
    "resolve_env",
    "list_references",
]

MAX_NESTING_DEPTH = 32
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for every error raised by this module."""


class EnvTemplateError(EnvResolveError):
    """A template or input record is malformed."""


class EnvCycleError(EnvResolveError):
    """Variables reference each other in a cycle.

    ``path`` is the reference chain that closes the cycle, e.g. ``("A", "B", "A")``.
    """

    def __init__(self, path: tuple[str, ...]) -> None:
        self.path: tuple[str, ...] = path
        super().__init__("cyclic environment reference: " + " -> ".join(path))


class EnvMissingError(EnvResolveError):
    """A referenced variable is undefined and has no default.

    ``name`` is the missing variable; ``path`` is the chain of variables whose
    templates led to the reference, starting with the top-level key.
    """

    def __init__(self, name: str, path: tuple[str, ...]) -> None:
        self.name: str = name
        self.path: tuple[str, ...] = path
        chain = " -> ".join(path) if path else "<top level>"
        super().__init__(f"missing environment variable {name!r} (referenced via {chain})")


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Token, ...] | None


_Token = Union[str, _Ref]


# ---------------------------------------------------------------- validation

def _check_name(name: object, where: str) -> str:
    if not isinstance(name, str):
        raise EnvTemplateError(f"{where}: variable name must be str, got {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvTemplateError(f"{where}: invalid variable name {name!r}")
    return name


def _check_mapping(value: object, where: str) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise EnvTemplateError(f"{where}: expected a mapping, got {type(value).__name__}")
    for key, item in value.items():
        _check_name(key, where)
        if not isinstance(item, str):
            raise EnvTemplateError(
                f"{where}: value for {key!r} must be str, got {type(item).__name__}"
            )
    return value


def _check_layers(layers: object) -> Sequence[Mapping[str, str]]:
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise EnvTemplateError(f"layers must be a sequence of mappings, got {type(layers).__name__}")
    for index, layer in enumerate(layers):
        _check_mapping(layer, f"layers[{index}]")
    return layers


# ------------------------------------------------------------------- parsing

def _parse_seq(text: str, pos: int, depth: int, in_default: bool) -> tuple[tuple[_Token, ...], int]:
    """Parse tokens from ``pos``.

    When ``in_default`` is true, parsing stops at the unmatched ``}`` and the
    index of that brace is returned; otherwise it runs to the end of ``text``.
    """
    tokens: list[_Token] = []
    literal: list[str] = []

    def flush() -> None:
        if literal:
            tokens.append("".join(literal))
            literal.clear()

    while pos < len(text):
        char = text[pos]
        if char == "}" and in_default:
            flush()
            return tuple(tokens), pos
        if char == "$" and text.startswith("${", pos):
            if depth >= MAX_NESTING_DEPTH:
                raise EnvTemplateError(f"nesting deeper than {MAX_NESTING_DEPTH} at offset {pos}")
            flush()
            ref, pos = _parse_ref(text, pos, depth)
            tokens.append(ref)
            continue
        literal.append(char)
        pos += 1
    if in_default:
        raise EnvTemplateError("unterminated '${' default expression")
    flush()
    return tuple(tokens), pos


def _parse_ref(text: str, start: int, depth: int) -> tuple[_Ref, int]:
    """Parse one ``${...}`` starting at ``start`` (which points at ``$``)."""
    name_match = _NAME_RE.match(text, start + 2)
    if name_match is None:
        raise EnvTemplateError(f"invalid variable reference at offset {start}")
    name = name_match.group(0)
    pos = name_match.end()
    if pos < len(text) and text[pos] == "}":
        return _Ref(name, None), pos + 1
    if text.startswith(":-", pos):
        default, close = _parse_seq(text, pos + 2, depth + 1, in_default=True)
        return _Ref(name, default), close + 1
    raise EnvTemplateError(f"malformed reference for {name!r} at offset {start}")


def _parse(template: str) -> tuple[_Token, ...]:
    tokens, _ = _parse_seq(template, 0, 0, in_default=False)
    return tokens


def _walk_names(tokens: tuple[_Token, ...], out: set[str]) -> None:
    for token in tokens:
        if isinstance(token, _Ref):
            out.add(token.name)
            if token.default is not None:
                _walk_names(token.default, out)


def _check_template(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise EnvTemplateError(f"{where}: template must be str, got {type(value).__name__}")
    return value


# ----------------------------------------------------------------- resolving

@dataclass
class _Context:
    templates: dict[str, tuple[_Token, ...]]
    environ: Mapping[str, str]
    resolved: dict[str, str]


def _expand(tokens: tuple[_Token, ...], ctx: _Context, stack: tuple[str, ...]) -> str:
    parts: list[str] = []
    for token in tokens:
        if isinstance(token, str):
            parts.append(token)
        else:
            parts.append(_lookup(token, ctx, stack))
    return "".join(parts)


def _lookup(ref: _Ref, ctx: _Context, stack: tuple[str, ...]) -> str:
    name = ref.name
    if name in stack:
        idx = stack.index(name)
        raise EnvCycleError(stack[idx:] + (name,))
    if name in ctx.templates:
        if name not in ctx.resolved:
            ctx.resolved[name] = _expand(ctx.templates[name], ctx, stack + (name,))
        return ctx.resolved[name]
    if name in ctx.environ:
        return ctx.environ[name]
    if ref.default is not None:
        return _expand(ref.default, ctx, stack + (name,))
    raise EnvMissingError(name, stack)


# -------------------------------------------------------------- public API

def resolve_env(
    layers: Sequence[Mapping[str, str]],
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Resolve the template ``layers`` into a dict with sorted keys.

    ``layers[0]`` has the highest priority.  ``environ`` is an optional literal
    fallback for names no layer defines; ``None`` means no fallback.

    Raises :class:`EnvTemplateError` for malformed input, :class:`EnvCycleError`
    for cyclic references and :class:`EnvMissingError` for undefined variables
    without defaults.
    """
    checked_layers = _check_layers(layers)
    if environ is None:
        checked_environ: Mapping[str, str] = {}
    else:
        checked_environ = _check_mapping(environ, "environ")

    raw: dict[str, str] = {}
    for layer in checked_layers:
        for key in sorted(layer):
            raw.setdefault(key, layer[key])

    templates: dict[str, tuple[_Token, ...]] = {}
    for key in sorted(raw):
        templates[key] = _parse(_check_template(raw[key], f"variable {key!r}"))

    ctx = _Context(templates=templates, environ=checked_environ, resolved={})
    result: dict[str, str] = {}
    for key in sorted(templates):
        result[key] = _lookup(_Ref(key, None), ctx, ())
    return result


def list_references(template: str) -> tuple[str, ...]:
    """Return the sorted, unique variable names referenced by ``template``.

    Names inside default expressions are included.  Raises
    :class:`EnvTemplateError` for a malformed template.
    """
    _check_template(template, "template")
    names: set[str] = set()
    _walk_names(_parse(template), names)
    return tuple(sorted(names))
