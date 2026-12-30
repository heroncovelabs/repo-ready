"""Resolve layered environment variable templates (variant d30a-066).

Templates use two reference forms::

    ${NAME}            value of NAME; error if NAME is undefined
    ${NAME:-DEFAULT}   value of NAME when it is defined and non-empty,
                       otherwise DEFAULT (which may contain references)

Any other ``$`` is literal text.  Defaults may nest references, and literal braces
inside a default must be balanced; an unterminated reference is a syntax
error.

Lookup order for a name is: the templates being resolved (highest priority),
then each layer in the order given (first layer defining the name wins).
Every value found in a template or layer is itself a template and is expanded
recursively.  A reference that re-enters a name already being expanded raises
:class:`CycleError`.  An undefined reference without a default raises
:class:`MissingKeyError` in strict mode; in non-strict mode it expands to the
empty string and is reported in :attr:`EnvResolution.missing`.

The module is pure stdlib, performs no I/O and never reads ``os.environ``.
All inputs are validated eagerly, including records that cannot affect the
result, so malformed input is always reported.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "MAX_DEPTH",
    "CycleError",
    "EnvResolution",
    "EnvResolveError",
    "Literal",
    "MissingKeyError",
    "Ref",
    "ResolvedVar",
    "TemplateSyntaxError",
    "parse_template",
    "referenced_names",
    "resolve_env",
]

MAX_DEPTH = 64
"""Maximum nesting of references while expanding one value."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for invalid input or unresolvable templates."""


class TemplateSyntaxError(EnvResolveError):
    """A template is malformed. ``position`` is the offset into its text."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


class CycleError(EnvResolveError):
    """A reference re-entered a name that is still being expanded."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("cyclic reference: " + " -> ".join(cycle))
        self.cycle = cycle


class MissingKeyError(EnvResolveError):
    """An undefined name was referenced without a default in strict mode."""

    def __init__(self, name: str, path: tuple[str, ...]) -> None:
        via = f" (referenced via {' -> '.join(path)})" if path else ""
        super().__init__(f"undefined variable {name!r}{via}")
        self.name = name
        self.path = path


@dataclass(frozen=True)
class Literal:
    """Plain text inside a template."""

    text: str


@dataclass(frozen=True)
class Ref:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when no default was written, and a (possibly
    empty) tuple of nodes when ``:-`` was written.
    """

    name: str
    default: "tuple[Node, ...] | None" = None


Node = Union[Literal, Ref]


@dataclass(frozen=True)
class ResolvedVar:
    """One resolved template value."""

    name: str
    value: str


@dataclass(frozen=True)
class EnvResolution:
    """Result of :func:`resolve_env`.

    ``values`` is sorted by name.  ``missing`` is the sorted, de-duplicated
    list of undefined names expanded to ``""`` (always empty in strict mode).
    """

    values: tuple[ResolvedVar, ...]
    missing: tuple[str, ...]

    def to_dict(self) -> dict[str, str]:
        return {item.name: item.value for item in self.values}


# ---------------------------------------------------------------- validation


def _check_name(name: str, where: str) -> None:
    if not isinstance(name, str):
        raise TypeError(f"{where}: variable name must be str, got {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvResolveError(f"{where}: invalid variable name {name!r}")


def _check_mapping(mapping: object, where: str) -> None:
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{where} must be a Mapping, got {type(mapping).__name__}")
    for key, value in mapping.items():
        _check_name(key, where)
        if not isinstance(value, str):
            raise TypeError(
                f"{where}: value for {key!r} must be str, got {type(value).__name__}"
            )


# ------------------------------------------------------------------- parsing


def _parse_nodes(text: str, pos: int, in_default: bool) -> tuple[tuple[Node, ...], int]:
    nodes: list[Node] = []
    buf: list[str] = []
    length = len(text)

    def flush() -> None:
        if buf:
            nodes.append(Literal("".join(buf)))
            buf.clear()

    depth = 0  # unclosed literal '{' inside a default
    while pos < length:
        if text.startswith("${", pos):
            flush()
            ref, pos = _parse_ref(text, pos)
            nodes.append(ref)
            continue
        char = text[pos]
        if in_default and char == "}":
            if depth == 0:
                break
            depth -= 1
        elif in_default and char == "{":
            depth += 1
        buf.append(char)
        pos += 1
    if in_default and pos >= length:
        raise TemplateSyntaxError("unterminated default (missing '}')", length)
    flush()
    return tuple(nodes), pos


def _parse_ref(text: str, start: int) -> tuple[Ref, int]:
    name_start = start + 2
    match = _NAME_RE.match(text, name_start)
    if match is None:
        raise TemplateSyntaxError("expected variable name after '${'", name_start)
    name = match.group(0)
    pos = match.end()
    if pos < len(text) and text[pos] == "}":
        return Ref(name), pos + 1
    if text.startswith(":-", pos):
        default, end = _parse_nodes(text, pos + 2, in_default=True)
        # _parse_nodes stops only at '}' when in_default, or at end of text
        # (which it reports as an error), so text[end] is always '}' here.
        return Ref(name, default), end + 1
    raise TemplateSyntaxError(f"expected '}}' or ':-' after variable {name!r}", pos)


def parse_template(text: str) -> tuple[Node, ...]:
    """Parse a template string into literal and reference nodes.

    Raises :class:`TypeError` for a non-str argument and
    :class:`TemplateSyntaxError` for a malformed reference.
    """
    if not isinstance(text, str):
        raise TypeError(f"template must be str, got {type(text).__name__}")
    nodes, end = _parse_nodes(text, 0, in_default=False)
    if end != len(text):  # pragma: no cover - top level only stops at end
        raise TemplateSyntaxError("unexpected text", end)
    return nodes


def _collect_names(nodes: tuple[Node, ...], out: set[str]) -> None:
    for node in nodes:
        if isinstance(node, Ref):
            out.add(node.name)
            if node.default is not None:
                _collect_names(node.default, out)


def referenced_names(text: str) -> tuple[str, ...]:
    """Sorted, de-duplicated names referenced anywhere in ``text``, defaults included."""
    names: set[str] = set()
    _collect_names(parse_template(text), names)
    return tuple(sorted(names))


# ----------------------------------------------------------------- resolution


class _Resolver:
    def __init__(self, levels: list[dict[str, tuple[Node, ...]]], strict: bool) -> None:
        self._levels = levels
        self._strict = strict
        self._memo: dict[str, str] = {}
        self.missing: set[str] = set()

    def _lookup(self, name: str) -> tuple[Node, ...] | None:
        for level in self._levels:
            if name in level:
                return level[name]
        return None

    def value_of(self, name: str, stack: tuple[str, ...]) -> str | None:
        """Expanded value of ``name``, or ``None`` when it is undefined."""
        if name in self._memo:
            return self._memo[name]
        if name in stack:
            start = stack.index(name)
            raise CycleError(stack[start:] + (name,))
        nodes = self._lookup(name)
        if nodes is None:
            return None
        if len(stack) >= MAX_DEPTH:
            raise EnvResolveError(
                f"reference nesting exceeds {MAX_DEPTH} levels at {name!r}"
            )
        value = self.expand(nodes, stack + (name,))
        self._memo[name] = value
        return value

    def expand(self, nodes: tuple[Node, ...], stack: tuple[str, ...]) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, Literal):
                parts.append(node.text)
                continue
            value = self.value_of(node.name, stack)
            if node.default is not None and (value is None or value == ""):
                parts.append(self.expand(node.default, stack))
            elif value is None:
                if self._strict:
                    raise MissingKeyError(node.name, stack)
                self.missing.add(node.name)
            else:
                parts.append(value)
        return "".join(parts)


def resolve_env(
    templates: Mapping[str, str],
    layers: Sequence[Mapping[str, str]] = (),
    *,
    strict: bool = True,
) -> EnvResolution:
    """Resolve every template in ``templates`` against ``layers``.

    ``templates`` maps variable names to template strings and has the highest
    lookup priority.  ``layers`` is a sequence of mappings searched in order.
    Output is sorted by name, so the result is deterministic.

    Raises :class:`TypeError` for wrongly typed arguments or records,
    :class:`EnvResolveError` for invalid names, :class:`TemplateSyntaxError`,
    :class:`CycleError`, and (in strict mode) :class:`MissingKeyError`.
    """
    _check_mapping(templates, "templates")
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a Sequence of Mappings, got {type(layers).__name__}")
    if type(strict) is not bool:
        raise TypeError(f"strict must be bool, got {type(strict).__name__}")
    for index, layer in enumerate(layers):
        _check_mapping(layer, f"layers[{index}]")

    levels: list[dict[str, tuple[Node, ...]]] = []
    for label, mapping in [("templates", templates)] + [
        (f"layers[{i}]", layer) for i, layer in enumerate(layers)
    ]:
        parsed: dict[str, tuple[Node, ...]] = {}
        for name, text in mapping.items():
            try:
                parsed[name] = parse_template(text)
            except TemplateSyntaxError as exc:
                raise TemplateSyntaxError(
                    f"{label}[{name!r}]: {exc}", exc.position
                ) from None
        levels.append(parsed)

    resolver = _Resolver(levels, strict)
    resolved_list: list[ResolvedVar] = []
    for name in sorted(templates):
        value = resolver.value_of(name, ())
        if value is None:  # pragma: no cover - templates are always defined
            raise AssertionError(f"template {name!r} vanished during resolution")
        resolved_list.append(ResolvedVar(name, value))
    resolved = tuple(resolved_list)
    return EnvResolution(values=resolved, missing=tuple(sorted(resolver.missing)))
