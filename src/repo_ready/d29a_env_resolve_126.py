"""Resolve layered environment variable templates (variant d29a-126).

Templates use the shell-style forms ``${NAME}`` and ``${NAME:-default}``.
A default may itself contain references, and a lone ``$`` that is not followed
by ``{`` is literal text.  Only ``:-`` is supported as a modifier; any other
text inside ``${...}`` is rejected.

Name lookup order for a reference ``NAME``:

1. ``templates`` (the declared templates, which are themselves expanded);
2. ``layers`` in the order given, the first layer that holds ``NAME`` wins.

Values found in a layer are templates too and are expanded the same way.  As in
shell ``${NAME:-default}``, the default is used when ``NAME`` is absent *or*
empty.  A reference without a default to an absent name raises
:class:`MissingKeyError`; a reference that loops back onto a name already being
expanded raises :class:`CycleError`.

Every record is validated before resolution starts, including records that
would be shadowed or never referenced.  Error messages carry variable names and
reference paths only, never values, so secrets are not echoed.

The module uses only the standard library and performs no I/O.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "MAX_DEPTH",
    "CycleError",
    "EnvResolveError",
    "MalformedTemplateError",
    "MissingKeyError",
    "ResolvedEnv",
    "resolve_templates",
    "validate_name",
]

MAX_DEPTH = 100
"""Maximum reference nesting (default nesting and chained lookups)."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for resolution failures caused by the input data."""


class MalformedTemplateError(EnvResolveError):
    """A template contains an unterminated or unsupported ``${...}`` reference.

    ``key`` names the record that holds the template; ``offset`` is the index of
    the offending character inside that record's value (values are not stored).
    """

    def __init__(self, key: str, offset: int, reason: str) -> None:
        self.key = key
        self.offset = offset
        self.reason = reason
        super().__init__(f"malformed template for {key!r} at offset {offset}: {reason}")


class MissingKeyError(EnvResolveError):
    """A reference without a default names a variable that is not defined.

    ``key`` is the missing variable and ``chain`` is the reference path that led
    to it, starting at the output key being resolved.
    """

    def __init__(self, key: str, chain: tuple[str, ...]) -> None:
        self.key = key
        self.chain = chain
        message = f"missing environment key {key!r}"
        if chain:
            message += " (referenced via " + " -> ".join(chain) + ")"
        super().__init__(message)


class CycleError(EnvResolveError):
    """A reference chain loops back onto a variable already being expanded.

    ``chain`` is the full loop, starting and ending with the repeated name.
    """

    def __init__(self, chain: tuple[str, ...]) -> None:
        self.chain = chain
        super().__init__("reference cycle: " + " -> ".join(chain))


@dataclass(frozen=True)
class ResolvedEnv:
    """Resolved values, ordered by variable name.

    ``values`` is a tuple of ``(name, value)`` pairs sorted by name, so equal
    inputs always produce equal results.
    """

    values: tuple[tuple[str, str], ...]

    def as_dict(self) -> dict[str, str]:
        """Return the resolved values as a new dictionary (sorted by name)."""
        return dict(self.values)

    def __getitem__(self, name: str) -> str:
        for key, value in self.values:
            if key == name:
                return value
        raise KeyError(name)


@dataclass(frozen=True)
class _Literal:
    text: str


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Literal | _Ref, ...] | None


_Node = _Literal | _Ref


class _Parser:
    """Recursive-descent parser for one template value."""

    def __init__(self, key: str, text: str) -> None:
        self._key = key
        self._text = text

    def parse(self) -> tuple[_Node, ...]:
        nodes, pos = self._nodes(0, 0, in_default=False)
        assert pos == len(self._text)
        return nodes

    def _fail(self, pos: int, reason: str) -> MalformedTemplateError:
        return MalformedTemplateError(self._key, pos, reason)

    def _nodes(self, pos: int, depth: int, *, in_default: bool) -> tuple[tuple[_Node, ...], int]:
        text = self._text
        nodes: list[_Node] = []
        buf: list[str] = []
        while pos < len(text):
            char = text[pos]
            if in_default and char == "}":
                break
            if char == "$" and text.startswith("{", pos + 1):
                if buf:
                    nodes.append(_Literal("".join(buf)))
                    buf = []
                ref, pos = self._ref(pos + 2, depth)
                nodes.append(ref)
                continue
            buf.append(char)
            pos += 1
        if in_default and pos >= len(text):
            raise self._fail(pos, "unterminated '${' reference")
        if buf:
            nodes.append(_Literal("".join(buf)))
        return tuple(nodes), pos

    def _ref(self, pos: int, depth: int) -> tuple[_Ref, int]:
        if depth >= MAX_DEPTH:
            raise self._fail(pos, f"reference nesting exceeds {MAX_DEPTH}")
        match = _NAME_RE.match(self._text, pos)
        if match is None:
            raise self._fail(pos, "expected a variable name after '${'")
        name = match.group()
        pos = match.end()
        if pos >= len(self._text):
            raise self._fail(pos, "unterminated '${' reference")
        if self._text[pos] == "}":
            return _Ref(name, None), pos + 1
        if self._text.startswith(":-", pos):
            default, end = self._nodes(pos + 2, depth + 1, in_default=True)
            # _nodes stops only on '}' inside a default, so end is in range.
            return _Ref(name, default), end + 1
        raise self._fail(pos, "unsupported modifier (only ':-' is allowed)")


def validate_name(name: object) -> str:
    """Return ``name`` if it is a valid variable name, else raise.

    Valid names match ``[A-Za-z_][A-Za-z0-9_]*``.  A non-string raises
    :class:`TypeError`; a string that is not a valid name raises
    :class:`ValueError`.
    """
    if not isinstance(name, str):
        raise TypeError(f"variable name must be str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise ValueError(f"invalid variable name {name!r}")
    return name


def _validate_mapping(label: str, data: object) -> Mapping[str, str]:
    if not isinstance(data, Mapping):
        raise TypeError(f"{label} must be a Mapping, not {type(data).__name__}")
    for name, value in data.items():
        validate_name(name)
        if not isinstance(value, str):
            raise TypeError(
                f"{label}[{name!r}] must be str, not {type(value).__name__}"
            )
    return data


def _validate_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of Mappings, not {type(layers).__name__}")
    checked = []
    for index, layer in enumerate(layers):
        checked.append(_validate_mapping(f"layers[{index}]", layer))
    return tuple(checked)


@dataclass
class _Context:
    templates: dict[str, tuple[_Node, ...]]
    layers: dict[str, tuple[_Node, ...]]


def _lookup(name: str, ctx: _Context) -> tuple[_Node, ...] | None:
    if name in ctx.templates:
        return ctx.templates[name]
    return ctx.layers.get(name)


def _expand(nodes: tuple[_Node, ...], ctx: _Context, stack: tuple[str, ...]) -> str:
    parts: list[str] = []
    for node in nodes:
        if isinstance(node, _Literal):
            parts.append(node.text)
        else:
            parts.append(_resolve_ref(node, ctx, stack))
    return "".join(parts)


def _resolve_ref(ref: _Ref, ctx: _Context, stack: tuple[str, ...]) -> str:
    if ref.name in stack:
        raise CycleError((*stack, ref.name))
    nodes = _lookup(ref.name, ctx)
    if nodes is None or _is_empty(nodes):
        if ref.default is None:
            if nodes is None:
                raise MissingKeyError(ref.name, stack)
            return ""
        return _expand(ref.default, ctx, stack)
    if len(stack) >= MAX_DEPTH:
        raise EnvResolveError(f"reference chain exceeds {MAX_DEPTH} variables")
    return _expand(nodes, ctx, (*stack, ref.name))


def _is_empty(nodes: tuple[_Node, ...]) -> bool:
    """True when a parsed value expands to the empty string without lookups."""
    return not nodes


def resolve_templates(
    templates: Mapping[str, str],
    layers: Sequence[Mapping[str, str]] | None = None,
) -> ResolvedEnv:
    """Expand every template and return the results sorted by name.

    ``templates`` maps output names to template strings and is required.
    ``layers`` is an optional sequence of mappings searched in order; ``None``
    and an empty sequence both mean no layers.  All names and values are
    validated, and all templates are parsed, before any expansion happens.

    Raises :class:`TypeError` for wrongly typed arguments, :class:`ValueError`
    for invalid variable names, :class:`MalformedTemplateError` for bad syntax,
    :class:`MissingKeyError` for an undefined reference without a default,
    and :class:`CycleError` for a reference loop.
    """
    checked_templates = _validate_mapping("templates", templates)
    checked_layers = () if layers is None else _validate_layers(layers)

    ctx = _Context(templates={}, layers={})
    for name, value in checked_templates.items():
        ctx.templates[name] = _Parser(name, value).parse()
    for layer in checked_layers:
        for name, value in layer.items():
            nodes = _Parser(name, value).parse()
            ctx.layers.setdefault(name, nodes)

    resolved = tuple(
        (name, _resolve_ref(_Ref(name, None), ctx, ())) for name in sorted(ctx.templates)
    )
    return ResolvedEnv(values=resolved)
