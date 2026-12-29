"""Resolve layered environment variable templates (variant d29a-046).

Templates use the shell-style forms ``${NAME}`` and ``${NAME:-default}``.
``$$`` yields a literal ``$``; a ``$`` followed by anything else is literal.
A default may itself contain references, to any depth up to
``MAX_TEMPLATE_NESTING``. As in POSIX shells, ``:-`` applies the default when
the variable is unset *or empty*.

Layers are ordered mappings of variable name to raw template text. For a name
defined in several layers the first layer that defines it wins, so callers
pass the most specific layer first. Every value is itself a template and is
resolved against all layers, with memoisation.

Public API:

- ``resolve_env(layers)`` resolves every defined name and returns an
  ``EnvResolution`` whose ``values`` are sorted by name.
- ``resolve_template(template, layers)`` resolves one ad-hoc template string.

Failures raise subclasses of ``EnvResolveError`` (a ``ValueError``):
``TemplateSyntaxError``, ``MissingVariableError`` (carrying every missing
reference as a ``MissingReference``, sorted) and ``CyclicReferenceError``
(carrying the cycle as a tuple of names). Wrong argument types raise
``TypeError``. Error messages name variables and positions but never values.
Only the Python standard library is used and results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "MAX_REFERENCE_DEPTH",
    "MAX_TEMPLATE_NESTING",
    "CyclicReferenceError",
    "EnvResolution",
    "EnvResolveError",
    "MissingReference",
    "MissingVariableError",
    "TemplateSyntaxError",
    "resolve_env",
    "resolve_template",
]

MAX_TEMPLATE_NESTING = 16
MAX_REFERENCE_DEPTH = 100

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for every resolution failure caused by the input content."""


class TemplateSyntaxError(EnvResolveError):
    """A template is malformed; ``position`` is the offset in its text."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


class MissingVariableError(EnvResolveError):
    """One or more references have no value and no default."""

    def __init__(self, missing: tuple[MissingReference, ...]) -> None:
        described = ", ".join(_describe_missing(item) for item in missing)
        super().__init__(f"missing environment variables: {described}")
        self.missing = missing


class CyclicReferenceError(EnvResolveError):
    """A variable's value depends, directly or indirectly, on itself."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        super().__init__("cyclic environment reference: " + " -> ".join(cycle))
        self.cycle = cycle


@dataclass(frozen=True)
class MissingReference:
    """A reference to ``variable`` with no value, found inside ``key``'s template.

    ``key`` is ``None`` when the reference came from a template passed directly
    to ``resolve_template``.
    """

    key: str | None
    variable: str


@dataclass(frozen=True)
class EnvResolution:
    """Resolved variables, as ``(name, value)`` pairs sorted by name."""

    values: tuple[tuple[str, str], ...]

    def as_dict(self) -> dict[str, str]:
        return dict(self.values)


@dataclass(frozen=True)
class _Literal:
    text: str


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Literal | _Ref, ...] | None


_Node = _Literal | _Ref


def _describe_missing(item: MissingReference) -> str:
    if item.key is None:
        return f"{item.variable} (in template)"
    return f"{item.variable} (in {item.key})"


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def _merge_layers(layers: object) -> dict[str, str]:
    """Validate ``layers`` and return the first-wins merged name -> template map."""
    if not isinstance(layers, Sequence) or isinstance(layers, (str, bytes, bytearray)):
        raise TypeError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping")
        for name, template in layer.items():
            if not isinstance(name, str):
                raise TypeError(f"layer {index} has a non-string variable name")
            if not isinstance(template, str):
                raise TypeError(f"value of {name!r} in layer {index} must be a string")
            if _NAME_RE.fullmatch(name) is None:
                raise EnvResolveError(f"invalid variable name in layer {index}: {name!r}")
            merged.setdefault(name, template)
    return merged


def _check_template_arg(template: object) -> None:
    if not isinstance(template, str):
        raise TypeError("template must be a string")


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def _parse(text: str, label: str) -> tuple[_Node, ...]:
    nodes, end = _parse_seq(text, 0, label, 0, in_default=False)
    if end != len(text):  # pragma: no cover - defensive; parser consumes everything
        raise TemplateSyntaxError(f"unexpected '}}' in {label}", end)
    return nodes


def _parse_seq(
    text: str, pos: int, label: str, depth: int, in_default: bool
) -> tuple[tuple[_Node, ...], int]:
    nodes: list[_Node] = []
    buf: list[str] = []
    i = pos
    n = len(text)
    while i < n:
        char = text[i]
        if char == "}" and in_default:
            break
        if char == "$" and text.startswith("$", i + 1):
            buf.append("$")
            i += 2
            continue
        if char == "$" and text.startswith("{", i + 1):
            if buf:
                nodes.append(_Literal("".join(buf)))
                buf = []
            ref, i = _parse_ref(text, i + 2, label, depth)
            nodes.append(ref)
            continue
        buf.append(char)
        i += 1
    if in_default and i >= n:
        raise TemplateSyntaxError(f"unterminated default in {label}", i)
    if buf:
        nodes.append(_Literal("".join(buf)))
    return tuple(nodes), i


def _parse_ref(text: str, start: int, label: str, depth: int) -> tuple[_Ref, int]:
    """Parse a reference whose ``${`` ends just before ``start``."""
    if depth >= MAX_TEMPLATE_NESTING:
        raise TemplateSyntaxError(f"references nested deeper than {MAX_TEMPLATE_NESTING} in {label}", start)
    match = _NAME_RE.match(text, start)
    if match is None:
        raise TemplateSyntaxError(f"invalid variable name in {label}", start)
    name = match.group()
    after = match.end()
    if text.startswith(":-", after):
        default, end = _parse_seq(text, after + 2, label, depth + 1, in_default=True)
        # in_default guarantees text[end] == "}" here.
        return _Ref(name, default), end + 1
    if text.startswith("}", after):
        return _Ref(name, None), after + 1
    raise TemplateSyntaxError(f"malformed reference in {label}", after)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


class _Resolver:
    """Resolves templates against one merged name -> template map."""

    def __init__(self, templates: Mapping[str, str]) -> None:
        self._templates = templates
        self._parsed: dict[str, tuple[_Node, ...]] = {}
        self._cache: dict[str, str] = {}
        self.missing: list[MissingReference] = []

    def parsed(self, name: str) -> tuple[_Node, ...]:
        if name not in self._parsed:
            self._parsed[name] = _parse(self._templates[name], f"variable {name!r}")
        return self._parsed[name]

    def value(self, name: str, stack: tuple[str, ...]) -> str:
        if name in self._cache:
            return self._cache[name]
        if name in stack:
            start = stack.index(name)
            raise CyclicReferenceError(stack[start:] + (name,))
        if len(stack) >= MAX_REFERENCE_DEPTH:
            raise EnvResolveError(f"reference chain deeper than {MAX_REFERENCE_DEPTH} at {name!r}")
        result = self.evaluate(self.parsed(name), name, stack + (name,))
        self._cache[name] = result
        return result

    def evaluate(self, nodes: tuple[_Node, ...], owner: str | None, stack: tuple[str, ...]) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, _Literal):
                parts.append(node.text)
                continue
            if node.name in self._templates:
                current = self.value(node.name, stack)
                if current or node.default is None:
                    parts.append(current)
                else:
                    parts.append(self.evaluate(node.default, owner, stack))
            elif node.default is not None:
                parts.append(self.evaluate(node.default, owner, stack))
            else:
                self.missing.append(MissingReference(owner, node.name))
        return "".join(parts)


def _raise_if_missing(missing: list[MissingReference]) -> None:
    if missing:
        ordered = sorted(
            set(missing),
            key=lambda item: (item.key is None, item.key or "", item.variable),
        )
        raise MissingVariableError(tuple(ordered))


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def resolve_env(layers: Sequence[Mapping[str, str]]) -> EnvResolution:
    """Resolve every variable defined in ``layers``.

    Earlier layers take precedence. Raises ``MissingVariableError`` when any
    reference has neither a value nor a default, ``CyclicReferenceError`` on a
    reference cycle, and ``TemplateSyntaxError`` on a malformed template.
    An empty ``layers`` sequence resolves to an empty ``EnvResolution``.
    """
    templates = _merge_layers(layers)
    resolver = _Resolver(templates)
    for name in sorted(templates):
        resolver.parsed(name)
    values = tuple((name, resolver.value(name, ())) for name in sorted(templates))
    _raise_if_missing(resolver.missing)
    return EnvResolution(values)


def resolve_template(template: str, layers: Sequence[Mapping[str, str]]) -> str:
    """Resolve one template string against ``layers`` (same rules as ``resolve_env``)."""
    _check_template_arg(template)
    templates = _merge_layers(layers)
    nodes = _parse(template, "template")
    resolver = _Resolver(templates)
    result = resolver.evaluate(nodes, None, ())
    _raise_if_missing(resolver.missing)
    return result
