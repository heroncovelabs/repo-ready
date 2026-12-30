"""Resolve layered environment variable templates such as ``${VAR:-default}``.

Supported syntax inside a template string:

- ``${NAME}``: the value of ``NAME``; missing ``NAME`` is an error.
- ``${NAME:-DEFAULT}``: the value of ``NAME`` when it is set and non-empty,
  otherwise ``DEFAULT``.  ``DEFAULT`` may itself contain references, including
  nested ``${...}`` defaults.
- Any other text, including a ``$`` not followed by ``{`` and a ``}`` outside a
  reference, is copied literally.

``NAME`` is an identifier: ``[A-Za-z_][A-Za-z0-9_]*``.

Layers are tried in order; the first layer that defines a name supplies its
value, so earlier layers override later ones.  A value taken from a layer is
itself expanded as a template, which makes layered definitions such as
``BIN_DIR=${PREFIX}/bin`` work.  Referencing a name while it is being expanded
raises ``CycleError``; a name that no layer defines and that has no default
raises ``MissingVariableError`` carrying the chain of names that led to it.

Wrong argument types raise ``TypeError``.  Malformed names, malformed
templates, cycles, missing names, and over-deep nesting raise subclasses of
``EnvResolveError`` (a ``ValueError``).  Results never depend on dict insertion
order: ``resolve_all`` returns its keys sorted, and ``references`` is sorted.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "CycleError",
    "EnvResolveError",
    "MissingVariableError",
    "Ref",
    "TemplateSyntaxError",
    "parse_template",
    "references",
    "resolve_all",
    "resolve_template",
]

MAX_DEPTH = 64
"""Maximum nesting of defaults and of values expanded through other values."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for invalid templates, layers, and resolution failures."""


class TemplateSyntaxError(EnvResolveError):
    """A template or a layer value is malformed; ``offset`` is the position."""

    def __init__(self, message: str, offset: int) -> None:
        super().__init__(f"{message} at offset {offset}")
        self.offset = offset


class MissingVariableError(EnvResolveError):
    """``name`` is defined by no layer and has no default.

    ``path`` is the chain of names being expanded when it was hit, ending with
    ``name`` itself.
    """

    def __init__(self, name: str, path: tuple[str, ...]) -> None:
        self.name = name
        self.path = path
        super().__init__(f"missing environment variable {name!r} (via {' -> '.join(path)})")


class CycleError(EnvResolveError):
    """Expansion re-entered a name; ``cycle`` starts and ends with that name."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__(f"cyclic environment reference: {' -> '.join(cycle)}")


@dataclass(frozen=True)
class Ref:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when no ``:-`` clause was written, and a tuple of
    nodes (possibly empty) when it was.  Nodes are ``str`` literals or ``Ref``.
    """

    name: str
    default: tuple[str | Ref, ...] | None = None


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{what} must be str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvResolveError(f"{what} {name!r} is not a valid variable name")
    return name


def _check_template(template: object) -> str:
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    return template


def _check_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if not isinstance(layers, (list, tuple)):
        raise TypeError(f"layers must be list or tuple, not {type(layers).__name__}")
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layers[{index}] must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            _check_name(key, f"layers[{index}] key")
            if not isinstance(value, str):
                raise TypeError(
                    f"layers[{index}][{key!r}] must be str, not {type(value).__name__}"
                )
        checked.append(layer)
    return tuple(checked)


def _parse_sequence(
    text: str, pos: int, depth: int, in_default: bool
) -> tuple[tuple[str | Ref, ...], int]:
    nodes: list[str | Ref] = []
    literal: list[str] = []
    while pos < len(text):
        if in_default and text[pos] == "}":
            break
        if text.startswith("${", pos):
            if literal:
                nodes.append("".join(literal))
                literal = []
            ref, pos = _parse_ref(text, pos + 2, depth)
            nodes.append(ref)
            continue
        literal.append(text[pos])
        pos += 1
    if literal:
        nodes.append("".join(literal))
    return tuple(nodes), pos


def _parse_ref(text: str, pos: int, depth: int) -> tuple[Ref, int]:
    if depth >= MAX_DEPTH:
        raise TemplateSyntaxError(f"references nested deeper than {MAX_DEPTH}", pos)
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise TemplateSyntaxError("expected a variable name after '${'", pos)
    name = match.group(0)
    end = match.end()
    if text.startswith("}", end):
        return Ref(name), end + 1
    if text.startswith(":-", end):
        default, close = _parse_sequence(text, end + 2, depth + 1, in_default=True)
        if close >= len(text) or text[close] != "}":
            raise TemplateSyntaxError(f"unclosed reference to {name!r}", pos)
        return Ref(name, default), close + 1
    raise TemplateSyntaxError(f"expected '}}' or ':-' after variable name {name!r}", end)


def parse_template(template: str) -> tuple[str | Ref, ...]:
    """Split ``template`` into literal ``str`` pieces and ``Ref`` nodes.

    Raises ``TypeError`` if ``template`` is not a ``str`` and
    ``TemplateSyntaxError`` if it is malformed.
    """
    _check_template(template)
    nodes, pos = _parse_sequence(template, 0, 0, in_default=False)
    if pos != len(template):  # pragma: no cover - top level never stops early
        raise TemplateSyntaxError("unexpected text", pos)
    return nodes


def references(template: str) -> tuple[str, ...]:
    """Return the sorted, de-duplicated names written in ``template``.

    Names inside defaults are included.  Values that layers would supply are
    not inspected.
    """
    found: set[str] = set()

    def walk(nodes: tuple[str | Ref, ...]) -> None:
        for node in nodes:
            if isinstance(node, Ref):
                found.add(node.name)
                if node.default is not None:
                    walk(node.default)

    walk(parse_template(template))
    return tuple(sorted(found))


def _lookup(name: str, layers: tuple[Mapping[str, str], ...]) -> str | None:
    for layer in layers:
        if name in layer:
            return layer[name]
    return None


def _expand(
    nodes: tuple[str | Ref, ...],
    layers: tuple[Mapping[str, str], ...],
    stack: tuple[str, ...],
) -> str:
    parts: list[str] = []
    for node in nodes:
        if isinstance(node, str):
            parts.append(node)
        else:
            parts.append(_expand_ref(node, layers, stack))
    return "".join(parts)


def _expand_ref(ref: Ref, layers: tuple[Mapping[str, str], ...], stack: tuple[str, ...]) -> str:
    if ref.name in stack:
        start = stack.index(ref.name)
        raise CycleError(stack[start:] + (ref.name,))
    path = stack + (ref.name,)
    if len(path) > MAX_DEPTH:
        raise EnvResolveError(f"variable expansion deeper than {MAX_DEPTH} via {ref.name!r}")
    value = _lookup(ref.name, layers)
    if value:
        return _expand(parse_template(value), layers, path)
    if ref.default is not None:
        return _expand(ref.default, layers, path)
    if value is not None:
        return ""
    raise MissingVariableError(ref.name, path)


def resolve_template(template: str, layers: list[Mapping[str, str]] | tuple[Mapping[str, str], ...]) -> str:
    """Expand ``template`` against ``layers`` (earlier layers take precedence).

    An empty layer value counts as unset for ``:-``: the default is used.  A
    bare ``${NAME}`` whose layer value is empty expands to ``""``.

    Raises ``TypeError`` for wrong argument types, ``TemplateSyntaxError`` for
    malformed templates or values, ``CycleError`` for cyclic references,
    ``MissingVariableError`` for undefined names without defaults, and
    ``EnvResolveError`` for malformed layers or names.
    """
    _check_template(template)
    checked = _check_layers(layers)
    return _expand(parse_template(template), checked, ())


def resolve_all(
    templates: Mapping[str, str],
    layers: list[Mapping[str, str]] | tuple[Mapping[str, str], ...],
) -> dict[str, str]:
    """Resolve every template in ``templates``; the result's keys are sorted.

    Keys must be valid variable names and values must be strings.  Errors from
    any template propagate unchanged.
    """
    if not isinstance(templates, Mapping):
        raise TypeError(f"templates must be a mapping, not {type(templates).__name__}")
    checked_layers = _check_layers(layers)
    pairs: list[tuple[str, str]] = []
    for key, template in templates.items():
        _check_name(key, "template key")
        _check_template(template)
        pairs.append((key, template))
    resolved: dict[str, str] = {}
    for key, template in sorted(pairs):
        resolved[key] = _expand(parse_template(template), checked_layers, ())
    return resolved
