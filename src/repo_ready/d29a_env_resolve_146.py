"""Resolve layered environment variable templates such as ``${VAR:-default}``.

Templates are plain strings.  ``${NAME}`` references a variable and
``${NAME:-default}`` falls back to ``default`` when the variable is missing or
expands to the empty string (POSIX ``:-`` semantics).  Defaults may themselves
contain references, and so may the values stored in the layers, so resolution
is recursive.  A bare ``$`` that is not followed by ``{`` is literal text and a
``}`` outside a reference is literal text.

Layers are mappings searched in order: the first layer that defines a name
wins, so callers list the highest-priority layer first.  Every record of every
layer is validated and parsed up front, including records that the template
never reads, so a malformed record is reported deterministically rather than
depending on what is being resolved.

Errors:

- wrong Python types raise :class:`TypeError`;
- malformed names, records and templates raise :class:`EnvResolveError`
  subclasses, which derive from :class:`ValueError`;
- a reference that loops back to a variable being expanded raises
  :class:`EnvCycleError` with the cycle path;
- a reference that no layer defines and that has no default raises
  :class:`EnvMissingKeyError` with the chain of references that led to it.

Error messages name variables and positions but never echo values, so secrets
stored in the layers are not leaked through diagnostics.

The module uses only the standard library and performs no I/O.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Optional, Union

__all__ = [
    "EnvCycleError",
    "EnvMissingKeyError",
    "EnvResolveError",
    "Literal",
    "Node",
    "Reference",
    "TemplateSyntaxError",
    "parse_template",
    "resolve_template",
    "resolve_templates",
]

MAX_DEPTH = 64
"""Maximum reference-chain length and reference nesting depth."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for every malformed-input or resolution error in this module."""


class TemplateSyntaxError(EnvResolveError):
    """A template, layer record or variable name is malformed."""


class EnvMissingKeyError(EnvResolveError):
    """A referenced variable is undefined and has no default.

    ``name`` is the undefined variable and ``chain`` the variables being
    expanded when it was reached, outermost first.
    """

    def __init__(self, name: str, chain: tuple[str, ...]) -> None:
        self.name = name
        self.chain = chain
        message = f"undefined environment variable {name!r}"
        if chain:
            message += " (referenced via " + " -> ".join(chain) + ")"
        super().__init__(message)


class EnvCycleError(EnvResolveError):
    """Expansion loops back to a variable that is already being expanded.

    ``cycle`` is the closed path, for example ``("A", "B", "A")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cyclic environment reference: " + " -> ".join(cycle))


@dataclass(frozen=True)
class Literal:
    """Literal text inside a template."""

    text: str


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when no fallback was written, and otherwise the
    parsed fallback, which may be empty.
    """

    name: str
    default: Optional[tuple["Node", ...]]


Node = Union[Literal, Reference]


def _check_name(name: object, where: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{where} must be str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise TemplateSyntaxError(f"{where} {name!r} is not a valid variable name")
    return name


def _parse_nodes(text: str, pos: int, depth: int, in_default: bool) -> tuple[list[Node], int]:
    nodes: list[Node] = []
    buf: list[str] = []
    i = pos
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "}" and in_default:
            break
        if ch == "$" and i + 1 < n and text[i + 1] == "{":
            if buf:
                nodes.append(Literal("".join(buf)))
                buf = []
            reference, i = _parse_reference(text, i + 2, depth + 1)
            nodes.append(reference)
            continue
        buf.append(ch)
        i += 1
    if buf:
        nodes.append(Literal("".join(buf)))
    return nodes, i


def _parse_reference(text: str, start: int, depth: int) -> tuple[Reference, int]:
    if depth > MAX_DEPTH:
        raise TemplateSyntaxError(f"reference nesting deeper than {MAX_DEPTH} at position {start}")
    match = _NAME_RE.match(text, start)
    if match is None:
        raise TemplateSyntaxError(f"missing or invalid variable name at position {start}")
    name = match.group(0)
    end = match.end()
    if end < len(text) and text[end] == "}":
        return Reference(name, None), end + 1
    if text.startswith(":-", end):
        nodes, close = _parse_nodes(text, end + 2, depth, in_default=True)
        if close >= len(text):
            raise TemplateSyntaxError(f"unterminated reference to {name!r} at position {start - 2}")
        return Reference(name, tuple(nodes)), close + 1
    raise TemplateSyntaxError(
        f"expected '}}' or ':-' after variable name {name!r} at position {end}"
    )


def parse_template(template: str) -> tuple[Node, ...]:
    """Parse ``template`` into literal and reference nodes.

    Raises :class:`TypeError` if ``template`` is not a ``str`` and
    :class:`TemplateSyntaxError` if a reference is unterminated, has an invalid
    name, or nests deeper than :data:`MAX_DEPTH`.
    """
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    nodes, _ = _parse_nodes(template, 0, 0, in_default=False)
    return tuple(nodes)


_Layers = tuple[Mapping[str, tuple[Node, ...]], ...]


def _validate_layers(layers: object) -> _Layers:
    if not isinstance(layers, (list, tuple)):
        raise TypeError(f"layers must be a list or tuple, not {type(layers).__name__}")
    parsed: list[Mapping[str, tuple[Node, ...]]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a Mapping, not {type(layer).__name__}")
        table: dict[str, tuple[Node, ...]] = {}
        for key, value in layer.items():
            _check_name(key, f"layer {index} key")
            if not isinstance(value, str):
                raise TypeError(
                    f"layer {index} value for {key!r} must be str, not {type(value).__name__}"
                )
            table[key] = parse_template(value)
        parsed.append(table)
    return tuple(parsed)


def _find(name: str, layers: _Layers) -> Optional[tuple[Node, ...]]:
    for layer in layers:
        if name in layer:
            return layer[name]
    return None


def _expand(nodes: Sequence[Node], layers: _Layers, chain: tuple[str, ...]) -> str:
    parts: list[str] = []
    for node in nodes:
        if isinstance(node, Literal):
            parts.append(node.text)
        else:
            parts.append(_expand_reference(node, layers, chain))
    return "".join(parts)


def _expand_reference(ref: Reference, layers: _Layers, chain: tuple[str, ...]) -> str:
    if ref.name in chain:
        raise EnvCycleError(chain[chain.index(ref.name):] + (ref.name,))
    if len(chain) >= MAX_DEPTH:
        raise EnvResolveError(f"reference chain deeper than {MAX_DEPTH} at {ref.name!r}")
    raw = _find(ref.name, layers)
    if raw is not None:
        value = _expand(raw, layers, chain + (ref.name,))
        if value or ref.default is None:
            return value
    if ref.default is not None:
        return _expand(ref.default, layers, chain)
    raise EnvMissingKeyError(ref.name, chain)


def resolve_template(template: str, layers: Sequence[Mapping[str, str]]) -> str:
    """Expand ``template`` against ``layers`` (first layer wins).

    ``layers`` must be a list or tuple of mappings from variable name to value
    template.  Every record is validated even if the template does not read it.
    """
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    nodes = parse_template(template)
    parsed = _validate_layers(layers)
    return _expand(nodes, parsed, ())


def resolve_templates(
    templates: Mapping[str, str], layers: Sequence[Mapping[str, str]]
) -> dict[str, str]:
    """Resolve every value of ``templates`` and return them sorted by name.

    Keys of ``templates`` must be valid variable names.  All templates and all
    layer records are validated before any expansion happens.
    """
    if not isinstance(templates, Mapping):
        raise TypeError(f"templates must be a Mapping, not {type(templates).__name__}")
    names: list[str] = []
    for key, value in templates.items():
        _check_name(key, "template key")
        if not isinstance(value, str):
            raise TypeError(
                f"template value for {key!r} must be str, not {type(value).__name__}"
            )
        names.append(key)
    parsed_templates = {name: parse_template(templates[name]) for name in names}
    parsed_layers = _validate_layers(layers)
    return {
        name: _expand(parsed_templates[name], parsed_layers, ())
        for name in sorted(parsed_templates)
    }
