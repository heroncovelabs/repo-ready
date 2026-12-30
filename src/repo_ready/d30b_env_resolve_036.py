"""Resolve layered environment variable templates with ``${VAR:-default}``.

A template is a string that may contain placeholders:

- ``${NAME}`` -- the value of ``NAME``; a missing ``NAME`` is an error;
- ``${NAME:-DEFAULT}`` -- the value of ``NAME`` when it is set and non-empty,
  otherwise ``DEFAULT`` (which may itself contain placeholders);
- ``$`` not followed by ``{`` is literal text.

``NAME`` must be an identifier (``[A-Za-z_][A-Za-z0-9_]*``).

Variables come from *layers*: an ordered sequence of mappings where the first
layer that defines a name wins.  A variable value is itself a template and is
expanded recursively, so layers may reference each other.  Self-referencing
chains raise :class:`EnvCycleError` (with the cycle spelled out) and missing
names raise :class:`EnvMissingError` (with the reference chain that needed
them).

The module is pure: it performs no I/O, reads no ``os.environ`` and has no
third-party dependencies.  Every argument and every layer record is validated
before use, and invalid input raises :class:`EnvResolveError` (a
``ValueError``) or ``TypeError`` for values of the wrong Python type.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "EnvCycleError",
    "EnvMissingError",
    "EnvResolveError",
    "EnvSyntaxError",
    "ResolvedVariable",
    "extract_references",
    "resolve_all",
    "resolve_template",
]

DEFAULT_MAX_DEPTH = 32

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

class EnvResolveError(ValueError):
    """Base class for invalid input and resolution failures."""


class EnvSyntaxError(EnvResolveError):
    """A template or layer record is malformed."""


class EnvMissingError(EnvResolveError):
    """A referenced variable is not defined in any layer and has no default.

    ``name`` is the missing variable and ``chain`` the names being expanded
    when it was needed, outermost first.
    """

    def __init__(self, name: str, chain: tuple[str, ...]) -> None:
        self.name = name
        self.chain = chain
        via = " -> ".join(chain) if chain else "<template>"
        super().__init__(f"missing environment variable {name!r} (referenced via {via})")


class EnvCycleError(EnvResolveError):
    """Expansion revisits a variable.

    ``cycle`` lists the names around the loop, starting and ending with the
    repeated name, e.g. ``("A", "B", "A")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cyclic environment reference: " + " -> ".join(cycle))


@dataclass(frozen=True)
class ResolvedVariable:
    """A template expanded to its final value, keyed by its name."""

    name: str
    value: str


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Literal:
    text: str


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Node, ...] | None


_Node = Union[_Literal, _Ref]


def _check_text(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    return value


def _check_max_depth(max_depth: object) -> int:
    if type(max_depth) is not int:
        raise TypeError(f"max_depth must be int, not {type(max_depth).__name__}")
    if max_depth < 1:
        raise EnvResolveError(f"max_depth must be >= 1, got {max_depth}")
    return max_depth


def _parse(template: str, max_depth: int) -> tuple[_Node, ...]:
    nodes, end = _parse_seq(template, 0, in_default=False, depth=0, max_depth=max_depth)
    if end != len(template):  # pragma: no cover - defensive; _parse_seq consumes all
        raise EnvSyntaxError(f"unexpected text at offset {end}")
    return nodes


def _parse_seq(
    text: str, pos: int, *, in_default: bool, depth: int, max_depth: int
) -> tuple[tuple[_Node, ...], int]:
    if depth > max_depth:
        raise EnvSyntaxError(f"placeholder nesting exceeds max_depth {max_depth}")
    nodes: list[_Node] = []
    buf: list[str] = []
    n = len(text)
    while pos < n:
        ch = text[pos]
        if ch == "}" and in_default:
            break
        if ch == "$" and pos + 1 < n and text[pos + 1] == "{":
            if buf:
                nodes.append(_Literal("".join(buf)))
                buf = []
            ref, pos = _parse_ref(text, pos + 2, depth=depth, max_depth=max_depth)
            nodes.append(ref)
            continue
        buf.append(ch)
        pos += 1
    if buf:
        nodes.append(_Literal("".join(buf)))
    if in_default and (pos >= n or text[pos] != "}"):
        raise EnvSyntaxError("unterminated placeholder: missing '}'")
    return tuple(nodes), pos


def _parse_ref(text: str, pos: int, *, depth: int, max_depth: int) -> tuple[_Ref, int]:
    """Parse ``NAME}`` or ``NAME:-DEFAULT}`` starting just after ``${``."""
    m = _NAME_RE.match(text, pos)
    if m is None:
        if pos >= len(text):
            raise EnvSyntaxError("unterminated placeholder: missing '}'")
        raise EnvSyntaxError(f"invalid variable name at offset {pos}")
    name = m.group(0)
    pos = m.end()
    if pos >= len(text):
        raise EnvSyntaxError(f"unterminated placeholder for {name!r}: missing '}}'")
    if text[pos] == "}":
        return _Ref(name, None), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse_seq(
            text, pos + 2, in_default=True, depth=depth + 1, max_depth=max_depth
        )
        return _Ref(name, default), pos + 1  # skip the closing '}'
    raise EnvSyntaxError(f"invalid placeholder for {name!r} at offset {pos}")


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------

def _normalise_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if isinstance(layers, Mapping):
        items: list[object] = [layers]
    elif isinstance(layers, (list, tuple)):
        items = list(layers)
    else:
        raise TypeError(
            "layers must be a Mapping or a list/tuple of Mappings, "
            f"not {type(layers).__name__}"
        )
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(items):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a Mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            if type(key) is not str or _NAME_RE.fullmatch(key) is None:
                raise EnvSyntaxError(f"layer {index} has invalid variable name {key!r}")
            if type(value) is not str:
                raise TypeError(
                    f"layer {index} value for {key!r} must be str, not {type(value).__name__}"
                )
        checked.append(layer)
    return tuple(checked)


def _lookup(layers: tuple[Mapping[str, str], ...], name: str) -> str | None:
    for layer in layers:
        if name in layer:
            return layer[name]
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_references(template: str) -> tuple[str, ...]:
    """Return the sorted, de-duplicated variable names a template refers to.

    Names inside defaults count too.  Raises :class:`EnvSyntaxError` for a
    malformed template.
    """
    _check_text(template, "template")
    names: set[str] = set()

    def walk(nodes: tuple[_Node, ...]) -> None:
        for node in nodes:
            if isinstance(node, _Ref):
                names.add(node.name)
                if node.default is not None:
                    walk(node.default)

    walk(_parse(template, DEFAULT_MAX_DEPTH))
    return tuple(sorted(names))


def resolve_template(
    template: str, layers: object, *, max_depth: int = DEFAULT_MAX_DEPTH
) -> str:
    """Expand ``template`` against ``layers`` and return the resulting string.

    ``layers`` is a single mapping or a list/tuple of mappings, searched in
    order.  ``max_depth`` bounds the reference chain length and placeholder
    nesting.

    Raises :class:`EnvSyntaxError` for a malformed template or layer record,
    :class:`EnvMissingError` for an undefined variable without a default,
    :class:`EnvCycleError` for a reference cycle, and :class:`EnvResolveError`
    when ``max_depth`` is exceeded.
    """
    _check_text(template, "template")
    checked = _normalise_layers(layers)
    depth_limit = _check_max_depth(max_depth)
    return _evaluate(_parse(template, depth_limit), checked, (), depth_limit)


def _evaluate(
    nodes: tuple[_Node, ...],
    layers: tuple[Mapping[str, str], ...],
    chain: tuple[str, ...],
    max_depth: int,
) -> str:
    parts: list[str] = []
    for node in nodes:
        if isinstance(node, _Literal):
            parts.append(node.text)
            continue
        name = node.name
        if name in chain:
            start = chain.index(name)
            raise EnvCycleError(chain[start:] + (name,))
        if len(chain) + 1 > max_depth:
            raise EnvResolveError(f"reference chain exceeds max_depth {max_depth}")
        inner = chain + (name,)
        value = _lookup(layers, name)
        if value is not None and value != "":
            parts.append(_evaluate(_parse(value, max_depth), layers, inner, max_depth))
        elif node.default is not None:
            parts.append(_evaluate(node.default, layers, inner, max_depth))
        elif value is not None:
            # Set but empty, and no default: an empty expansion.
            continue
        else:
            raise EnvMissingError(name, chain)
    return "".join(parts)


def resolve_all(
    templates: object, layers: object, *, max_depth: int = DEFAULT_MAX_DEPTH
) -> tuple[ResolvedVariable, ...]:
    """Resolve every ``name -> template`` entry and return them sorted by name.

    ``templates`` must be a Mapping whose keys are identifiers and whose values
    are strings.  Entries are validated and resolved in sorted key order, so
    the first failure is deterministic.
    """
    if not isinstance(templates, Mapping):
        raise TypeError(f"templates must be a Mapping, not {type(templates).__name__}")
    for key, value in templates.items():
        if type(key) is not str or _NAME_RE.fullmatch(key) is None:
            raise EnvSyntaxError(f"invalid variable name {key!r}")
        if type(value) is not str:
            raise TypeError(f"template for {key!r} must be str, not {type(value).__name__}")
    checked = _normalise_layers(layers)
    depth_limit = _check_max_depth(max_depth)
    results: list[ResolvedVariable] = []
    for name in sorted(templates):
        text = resolve_template(templates[name], checked, max_depth=depth_limit)
        results.append(ResolvedVariable(name=name, value=text))
    return tuple(results)
