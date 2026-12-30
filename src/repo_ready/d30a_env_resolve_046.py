"""Resolve layered environment variable templates of the form ``${VAR}`` and ``${VAR:-default}``.

The module is pure standard library and never touches ``os.environ`` itself:
callers pass the layers explicitly.  A *layer* is any :class:`~collections.abc.Mapping`
from ``str`` names to ``str`` values; layers are searched in order and the first
layer that defines a name wins.

Template syntax
    * ``${NAME}`` is replaced by the value of ``NAME``.  If ``NAME`` is defined
      in no layer, resolution fails (strict mode) or the reference is kept
      verbatim (non-strict mode, see :func:`resolve`).
    * ``${NAME:-DEFAULT}`` uses ``DEFAULT`` when ``NAME`` is undefined *or* empty,
      following POSIX shell semantics.  ``DEFAULT`` may itself contain references.
    * ``NAME`` matches ``[A-Za-z_][A-Za-z0-9_]*``.  A ``$`` that is not followed by
      ``{`` is literal text.  There is no escape syntax.
    * Values of layer entries are templates too and are expanded recursively.
      A chain of values that leads back to a name already being expanded raises
      :class:`CycleError`.

Errors
    * :class:`TypeError` is raised for values of the wrong Python type.
    * :class:`EnvResolveError` (a :class:`ValueError`) and its subclasses are raised
      for malformed content: bad names, bad syntax, cycles, missing keys and
      excessive nesting.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "MAX_DEPTH",
    "CircularReferenceError",
    "CycleError",
    "EnvResolveError",
    "Literal",
    "MissingKeyError",
    "Node",
    "Reference",
    "Resolution",
    "TemplateSyntaxError",
    "parse_template",
    "referenced_names",
    "resolve",
]

MAX_DEPTH = 64
"""Maximum nesting of defaults and of value expansions."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for malformed templates, layers and resolution failures."""


class TemplateSyntaxError(EnvResolveError):
    """A template is malformed.  ``offset`` is the character index of the problem."""

    def __init__(self, message: str, offset: int) -> None:
        super().__init__(f"{message} at offset {offset}")
        self.offset = offset


class MissingKeyError(EnvResolveError):
    """A reference without default names a variable defined in no layer.

    ``key`` is the missing name and ``chain`` the names being expanded when it
    was referenced (outermost first), empty for a reference in the top-level template.
    """

    def __init__(self, key: str, chain: tuple[str, ...]) -> None:
        self.key = key
        self.chain = chain
        message = f"missing environment variable {key!r}"
        if chain:
            message += f" (referenced from {' -> '.join(chain)})"
        super().__init__(message)


class CycleError(EnvResolveError):
    """Expanding a value leads back to a name that is already being expanded.

    ``chain`` is the full cycle, starting and ending with the repeated name.
    """

    def __init__(self, chain: tuple[str, ...]) -> None:
        self.chain = chain
        super().__init__("circular environment reference: " + " -> ".join(chain))


# Backwards-compatible alias for readers who prefer the longer name.
CircularReferenceError = CycleError


@dataclass(frozen=True)
class Literal:
    """Plain text in a template."""

    text: str


@dataclass(frozen=True)
class Reference:
    """A ``${NAME}`` or ``${NAME:-default}`` reference.

    ``default`` is ``None`` when no default was written, otherwise the parsed
    default (possibly empty).  ``offset`` is the index of the ``$``.
    """

    name: str
    default: tuple[Node, ...] | None
    offset: int


Node = Literal | Reference


@dataclass(frozen=True)
class Resolution:
    """Result of :func:`resolve`.

    ``text`` is the resolved string.  ``used`` holds names whose values were
    taken from a layer, ``defaulted`` names whose default was applied and
    ``missing`` names that were undefined and had no default (non-strict mode
    only, strict mode raises instead).  All three are sorted and de-duplicated.
    """

    text: str
    used: tuple[str, ...]
    defaulted: tuple[str, ...]
    missing: tuple[str, ...]


def _check_template(template: object) -> str:
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    return template


def _check_name(name: object, where: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{where} must be str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvResolveError(f"invalid variable name {name!r} in {where}")
    return name


def _parse_nodes(text: str, pos: int, in_default: bool, depth: int) -> tuple[tuple[Node, ...], int]:
    nodes: list[Node] = []
    buf: list[str] = []
    while pos < len(text):
        char = text[pos]
        if in_default and char == "}":
            break
        if char == "$" and text.startswith("${", pos):
            if buf:
                nodes.append(Literal("".join(buf)))
                buf = []
            reference, pos = _parse_reference(text, pos, depth)
            nodes.append(reference)
        else:
            buf.append(char)
            pos += 1
    if buf:
        nodes.append(Literal("".join(buf)))
    return tuple(nodes), pos


def _parse_reference(text: str, start: int, depth: int) -> tuple[Reference, int]:
    if depth + 1 > MAX_DEPTH:
        raise TemplateSyntaxError(f"references nested deeper than {MAX_DEPTH}", start)
    pos = start + 2
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise TemplateSyntaxError("expected a variable name after '${'", pos)
    name = match.group()
    pos = match.end()
    if pos < len(text) and text[pos] == "}":
        return Reference(name, None, start), pos + 1
    if not text.startswith(":-", pos):
        raise TemplateSyntaxError(f"expected '}}' or ':-' after {name!r}", pos)
    default, pos = _parse_nodes(text, pos + 2, True, depth + 1)
    if pos >= len(text):
        raise TemplateSyntaxError(f"unterminated reference to {name!r}", start)
    return Reference(name, default, start), pos + 1


def parse_template(template: str) -> tuple[Node, ...]:
    """Parse ``template`` into :class:`Literal` and :class:`Reference` nodes.

    Raises :class:`TypeError` for a non-``str`` template and
    :class:`TemplateSyntaxError` for malformed references.  An empty template
    gives an empty tuple.
    """
    nodes, _ = _parse_nodes(_check_template(template), 0, False, 0)
    return nodes


def _walk(nodes: tuple[Node, ...]) -> list[Reference]:
    found: list[Reference] = []
    for node in nodes:
        if isinstance(node, Reference):
            found.append(node)
            if node.default is not None:
                found.extend(_walk(node.default))
    return found


def referenced_names(template: str) -> tuple[str, ...]:
    """Return the sorted, de-duplicated names referenced in ``template``, including in defaults."""
    return tuple(sorted({ref.name for ref in _walk(parse_template(template))}))


def _check_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, not {type(layers).__name__}")
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            where = f"layer {index}"
            _check_name(key, f"{where} key")
            if not isinstance(value, str):
                raise TypeError(
                    f"{where} value for {key!r} must be str, not {type(value).__name__}"
                )
        checked.append(layer)
    return tuple(checked)


class _Context:
    def __init__(self, layers: tuple[Mapping[str, str], ...], strict: bool) -> None:
        self.layers = layers
        self.strict = strict
        self.parsed: dict[str, tuple[Node, ...]] = {}
        self.used: set[str] = set()
        self.defaulted: set[str] = set()
        self.missing: set[str] = set()

    def lookup(self, name: str) -> str | None:
        for layer in self.layers:
            if name in layer:
                return layer[name]
        return None


def _render(nodes: tuple[Node, ...], ctx: _Context, chain: tuple[str, ...]) -> str:
    out: list[str] = []
    for node in nodes:
        if isinstance(node, Literal):
            out.append(node.text)
            continue
        value = ctx.lookup(node.name)
        if value is not None and value != "":
            ctx.used.add(node.name)
            out.append(_expand_value(node.name, value, ctx, chain))
        elif node.default is not None:
            ctx.defaulted.add(node.name)
            out.append(_render(node.default, ctx, chain))
        elif value is not None:
            ctx.used.add(node.name)
        elif ctx.strict:
            raise MissingKeyError(node.name, chain)
        else:
            ctx.missing.add(node.name)
            out.append("${" + node.name + "}")
    return "".join(out)


def _expand_value(name: str, value: str, ctx: _Context, chain: tuple[str, ...]) -> str:
    if name in chain:
        raise CycleError((*chain[chain.index(name) :], name))
    if len(chain) + 1 > MAX_DEPTH:
        raise EnvResolveError(f"environment references nested deeper than {MAX_DEPTH}")
    nodes = ctx.parsed.get(value)
    if nodes is None:
        nodes = parse_template(value)
        ctx.parsed[value] = nodes
    return _render(nodes, ctx, (*chain, name))


def resolve(template: str, layers: Sequence[Mapping[str, str]], *, strict: bool = True) -> Resolution:
    """Resolve ``template`` against ``layers``.

    ``layers`` is searched in order; the first layer that defines a name wins.
    A variable that is set but empty counts as defined for a plain ``${NAME}``
    and as undefined for ``${NAME:-default}``.

    With ``strict=True`` (the default) an undefined name without default raises
    :class:`MissingKeyError`.  With ``strict=False`` the reference is kept as
    ``${NAME}`` in the text and the name is reported in ``Resolution.missing``.

    Every layer entry is validated, including entries the template never reads.
    Raises :class:`TypeError` for wrong types, and :class:`EnvResolveError` or
    :class:`TemplateSyntaxError` for malformed names, syntax, cycles and missing keys.
    """
    if not isinstance(strict, bool):
        raise TypeError(f"strict must be bool, not {type(strict).__name__}")
    parsed = parse_template(template)
    checked = _check_layers(layers)
    ctx = _Context(checked, strict)
    text = _render(parsed, ctx, ())
    return Resolution(
        text=text,
        used=tuple(sorted(ctx.used)),
        defaulted=tuple(sorted(ctx.defaulted)),
        missing=tuple(sorted(ctx.missing)),
    )
