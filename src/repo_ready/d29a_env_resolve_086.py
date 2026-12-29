"""Resolve layered environment variable templates (variant d29a-086).

A template is text containing references of the form ``${NAME}`` or
``${NAME:-default}``:

- ``${NAME}`` expands to the value of ``NAME``; a missing ``NAME`` is an error.
- ``${NAME:-default}`` expands to the value of ``NAME`` when it is set and
  non-empty, otherwise to ``default``.
- ``default`` may itself contain references, which are expanded in place.
- A value found in the environment is itself a template and is expanded with
  the same environment, which is what makes resolution *layered*.
- A ``$`` that is not followed by ``{`` is literal text. A bare ``}`` outside a
  reference is literal text; inside a default it closes the default, so a
  default cannot contain a literal ``}``.

Cycles (``A`` referencing ``A`` through any chain of values or defaults) raise
:class:`EnvCycleError` with the chain that closes the loop. Missing keys without
a default are collected over the whole template and reported together, sorted,
by :class:`EnvMissingKeyError`.

The module is pure standard library and never reads ``os.environ`` itself: the
caller passes the mapping (or a sequence of mappings) explicitly.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "EnvCycleError",
    "EnvMissingKeyError",
    "EnvResolveError",
    "EnvSyntaxError",
    "find_references",
    "resolve_env_template",
    "resolve_layered",
]

DEFAULT_MAX_DEPTH = 32

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for every resolution failure raised by this module."""


class EnvSyntaxError(EnvResolveError):
    """A template, or a value used as a template, is malformed."""

    def __init__(self, message: str, position: int | None = None) -> None:
        self.position = position
        where = "" if position is None else f" at offset {position}"
        super().__init__(f"{message}{where}")


class EnvCycleError(EnvResolveError):
    """A reference expands, directly or indirectly, into itself."""

    def __init__(self, chain: tuple[str, ...]) -> None:
        self.chain = chain
        super().__init__("environment reference cycle: " + " -> ".join(chain))


class EnvMissingKeyError(EnvResolveError):
    """One or more referenced keys are absent and have no default."""

    def __init__(self, keys: tuple[str, ...]) -> None:
        self.keys = keys
        super().__init__("missing environment keys: " + ", ".join(keys))


# ---------------------------------------------------------------------------
# Parsed representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Literal:
    text: str


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple["_Node", ...] | None


_Node = _Literal | _Ref


def _parse(text: str, max_depth: int) -> tuple[_Node, ...]:
    nodes, end = _parse_seq(text, 0, max_depth, nested=False)
    if end != len(text):  # pragma: no cover - top level stops only at end
        raise EnvSyntaxError("unexpected '}'", end)
    return nodes


def _parse_seq(
    text: str, pos: int, depth: int, nested: bool
) -> tuple[tuple[_Node, ...], int]:
    """Parse literal text and references starting at ``pos``.

    When ``nested`` is true (inside a default) a bare ``}`` ends the sequence and
    its index is returned; otherwise the sequence runs to the end of ``text``.
    """
    if depth < 0:
        raise EnvSyntaxError("references are nested too deeply", pos)
    nodes: list[_Node] = []
    literal: list[str] = []
    i = pos
    while i < len(text):
        ch = text[i]
        if ch == "}" and nested:
            break
        if ch == "$" and text.startswith("${", i):
            if literal:
                nodes.append(_Literal("".join(literal)))
                literal = []
            ref, i = _parse_ref(text, i, depth)
            nodes.append(ref)
            continue
        literal.append(ch)
        i += 1
    if nested and i >= len(text):
        raise EnvSyntaxError("unterminated reference: missing '}'", pos)
    if literal:
        nodes.append(_Literal("".join(literal)))
    return tuple(nodes), i


def _parse_ref(text: str, start: int, depth: int) -> tuple[_Ref, int]:
    """Parse one ``${...}`` reference beginning at ``start``."""
    name_start = start + 2
    match = _NAME_RE.match(text, name_start)
    if match is None:
        raise EnvSyntaxError("reference must start with a valid name after '${'", start)
    name = match.group(0)
    i = match.end()
    if i < len(text) and text[i] == "}":
        return _Ref(name, None), i + 1
    if text.startswith(":-", i):
        default, j = _parse_seq(text, i + 2, depth - 1, nested=True)
        if j >= len(text) or text[j] != "}":  # pragma: no cover - guarded above
            raise EnvSyntaxError("unterminated reference: missing '}'", start)
        return _Ref(name, default), j + 1
    if i >= len(text):
        raise EnvSyntaxError("unterminated reference: missing '}'", start)
    raise EnvSyntaxError(f"unsupported reference syntax after {name!r}", i)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _check_template(template: object) -> str:
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    return template


def _check_max_depth(max_depth: object) -> int:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError(f"max_depth must be int, not {type(max_depth).__name__}")
    if max_depth < 1:
        raise ValueError("max_depth must be at least 1")
    return max_depth


def _check_layer(index: int, layer: object) -> Mapping[str, str]:
    if not isinstance(layer, Mapping):
        raise TypeError(f"layer {index} must be a Mapping, not {type(layer).__name__}")
    for key, value in layer.items():
        if not isinstance(key, str) or _NAME_RE.fullmatch(key) is None:
            raise ValueError(f"layer {index} has an invalid key: {key!r}")
        if not isinstance(value, str):
            raise TypeError(
                f"layer {index} value for {key!r} must be str, not {type(value).__name__}"
            )
    return layer


def _check_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if not isinstance(layers, (list, tuple)):
        raise TypeError(f"layers must be a list or tuple, not {type(layers).__name__}")
    return tuple(_check_layer(i, layer) for i, layer in enumerate(layers))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


class _Resolver:
    def __init__(self, layers: tuple[Mapping[str, str], ...], max_depth: int) -> None:
        self._layers = layers
        self._max_depth = max_depth
        self._stack: list[str] = []
        self._missing: set[str] = set()

    def lookup(self, name: str) -> str | None:
        for layer in self._layers:
            if name in layer:
                return layer[name]
        return None

    def expand(self, nodes: tuple[_Node, ...]) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, _Literal):
                parts.append(node.text)
            else:
                parts.append(self._expand_ref(node))
        return "".join(parts)

    def _expand_ref(self, ref: _Ref) -> str:
        if ref.name in self._stack:
            start = self._stack.index(ref.name)
            raise EnvCycleError(tuple(self._stack[start:]) + (ref.name,))
        if len(self._stack) >= self._max_depth:
            raise EnvResolveError(
                f"reference depth exceeds max_depth={self._max_depth} at {ref.name!r}"
            )
        self._stack.append(ref.name)
        try:
            value = self.lookup(ref.name)
            if ref.default is None:
                if value is None:
                    self._missing.add(ref.name)
                    return ""
                return self._expand_value(value)
            if value:
                return self._expand_value(value)
            return self.expand(ref.default)
        finally:
            self._stack.pop()

    def _expand_value(self, value: str) -> str:
        # Values are templates too; parse with the remaining depth budget.
        nodes = _parse(value, self._max_depth - len(self._stack))
        return self.expand(nodes)

    def finish(self, result: str) -> str:
        if self._missing:
            raise EnvMissingKeyError(tuple(sorted(self._missing)))
        return result


def resolve_layered(
    template: str,
    layers: Sequence[Mapping[str, str]],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> str:
    """Resolve ``template`` against ``layers``, earlier layers taking precedence.

    A key is looked up in each layer in order and the first layer that defines
    it (even with an empty value) wins. ``${NAME:-default}`` falls back to the
    default when the winning value is empty.

    Raises ``TypeError`` / ``ValueError`` for malformed arguments and
    :class:`EnvResolveError` subclasses for template problems.
    """
    text = _check_template(template)
    checked = _check_layers(layers)
    depth = _check_max_depth(max_depth)
    nodes = _parse(text, depth)
    resolver = _Resolver(checked, depth)
    return resolver.finish(resolver.expand(nodes))


def resolve_env_template(
    template: str,
    env: Mapping[str, str],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> str:
    """Resolve ``template`` against a single environment mapping.

    Equivalent to :func:`resolve_layered` with one layer.
    """
    return resolve_layered(template, (env,), max_depth=max_depth)


def find_references(template: str) -> tuple[str, ...]:
    """Return the sorted, de-duplicated names referenced directly by ``template``.

    Names inside defaults are included; values found in an environment are not
    inspected because no environment is given.
    """
    text = _check_template(template)
    names: set[str] = set()

    def walk(nodes: tuple[_Node, ...]) -> None:
        for node in nodes:
            if isinstance(node, _Ref):
                names.add(node.name)
                if node.default is not None:
                    walk(node.default)

    walk(_parse(text, DEFAULT_MAX_DEPTH))
    return tuple(sorted(names))
