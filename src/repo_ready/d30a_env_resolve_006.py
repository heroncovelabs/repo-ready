"""Resolve layered environment variable templates (``${VAR:-default}``).

``resolve_env`` expands ``${NAME}`` and ``${NAME:-default}`` references in a
template string against an ordered sequence of environment layers.  Layers are
searched in order and the first layer that defines a name wins.  A value found
in a layer is itself a template and is expanded recursively, so layers can
reference one another.

Rules:

- ``NAME`` must match ``[A-Za-z_][A-Za-z0-9_]*``.
- ``${NAME:-default}`` uses ``default`` only when ``NAME`` is defined in no
  layer.  The default may contain nested references.  An empty default is
  allowed (``${NAME:-}``).
- A lone ``$`` that is not followed by ``{`` is literal text.
- A ``}`` outside a default is literal text.
- An unterminated or malformed reference raises :class:`EnvTemplateError`.
- A reference cycle (``A`` -> ``B`` -> ``A``) raises :class:`EnvCycleError`
  naming the cycle.
- A reference to a name that is defined nowhere and has no default raises
  :class:`MissingEnvKeyError` naming the key and the chain of references that
  led to it.

Results are deterministic: ``references`` lists the variable names in order of
first encounter during expansion, and layer lookup is order-based.  Inputs are
validated before use: the template must be ``str``, layers must be a sequence
of mappings whose keys are valid names and whose values are ``str``.  Nothing
is read from ``os.environ``; the function is pure and stdlib-only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "MAX_NESTING",
    "EnvCycleError",
    "EnvLayerError",
    "EnvResolution",
    "EnvResolveError",
    "EnvTemplateError",
    "MissingEnvKeyError",
    "resolve_env",
]

MAX_NESTING = 64
"""Maximum reference nesting depth, both in templates and in reference chains."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NAME_FULL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class EnvResolveError(ValueError):
    """Base class for every resolution failure raised by this module."""


class EnvTemplateError(EnvResolveError):
    """A template (or a layer value used as a template) is malformed."""


class EnvLayerError(EnvResolveError):
    """A layer record has an invalid name or value."""


class EnvCycleError(EnvResolveError):
    """A variable references itself, directly or through other variables."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("environment reference cycle: " + " -> ".join(cycle))


class MissingEnvKeyError(EnvResolveError):
    """A referenced variable is defined in no layer and has no default."""

    def __init__(self, key: str, chain: tuple[str, ...]) -> None:
        self.key = key
        self.chain = chain
        via = (" (referenced via " + " -> ".join(chain) + ")") if chain else ""
        super().__init__(f"missing environment variable {key!r}{via}")


@dataclass(frozen=True)
class EnvResolution:
    """Result of :func:`resolve_env`.

    ``value`` is the fully expanded text.  ``references`` holds every variable
    name encountered during expansion, in order of first encounter, without
    duplicates.
    """

    value: str
    references: tuple[str, ...]


# ---------------------------------------------------------------------------
# Template parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Ref:
    name: str
    default: Union[tuple["_Node", ...], None]


_Node = Union[str, _Ref]


def _parse(text: str, pos: int, depth: int, in_default: bool, origin: str) -> tuple[tuple[_Node, ...], int]:
    """Parse ``text`` from ``pos``; stop at ``}`` when ``in_default``.

    Returns the nodes and the index just past the parsed region (past the
    closing ``}`` when inside a default).
    """
    if depth > MAX_NESTING:
        raise EnvTemplateError(f"{origin}: reference nesting exceeds {MAX_NESTING}")
    nodes: list[_Node] = []
    literal: list[str] = []
    i = pos
    n = len(text)

    def flush() -> None:
        if literal:
            nodes.append("".join(literal))
            literal.clear()

    while i < n:
        ch = text[i]
        if ch == "}" and in_default:
            flush()
            return tuple(nodes), i + 1
        if ch == "$" and i + 1 < n and text[i + 1] == "{":
            flush()
            ref, i = _parse_ref(text, i + 2, depth + 1, origin)
            nodes.append(ref)
            continue
        literal.append(ch)
        i += 1
    if in_default:
        raise EnvTemplateError(f"{origin}: unterminated default value (missing '}}')")
    flush()
    return tuple(nodes), i


def _parse_ref(text: str, pos: int, depth: int, origin: str) -> tuple[_Ref, int]:
    """Parse the body of a reference starting just after ``${``."""
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise EnvTemplateError(f"{origin}: invalid variable name at offset {pos}")
    name = match.group(0)
    i = match.end()
    if i < len(text) and text[i] == "}":
        return _Ref(name, None), i + 1
    if text.startswith(":-", i):
        default, after = _parse(text, i + 2, depth, True, origin)
        return _Ref(name, default), after
    raise EnvTemplateError(
        f"{origin}: unterminated or unsupported reference for {name!r} at offset {i}"
    )


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _validate_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError("layers must be a sequence of mappings")
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layer {index} key must be str, not {type(key).__name__}")
            if _NAME_FULL_RE.match(key) is None:
                raise EnvLayerError(f"layer {index} has invalid variable name {key!r}")
            if not isinstance(value, str):
                raise TypeError(
                    f"layer {index} value for {key!r} must be str, not {type(value).__name__}"
                )
        checked.append(layer)
    return tuple(checked)


# ---------------------------------------------------------------------------
# Expansion
# ---------------------------------------------------------------------------


class _Expander:
    def __init__(self, layers: tuple[Mapping[str, str], ...]) -> None:
        self._layers = layers
        self._memo: dict[str, str] = {}
        self._stack: list[str] = []
        self._seen: dict[str, None] = {}

    def expand(self, nodes: tuple[_Node, ...]) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, str):
                parts.append(node)
            else:
                parts.append(self._ref(node))
        return "".join(parts)

    def _lookup(self, name: str) -> Union[str, None]:
        for layer in self._layers:
            if name in layer:
                return layer[name]
        return None

    def _ref(self, ref: _Ref) -> str:
        name = ref.name
        self._seen.setdefault(name, None)
        if name in self._memo:
            return self._memo[name]
        if name in self._stack:
            cycle = tuple(self._stack[self._stack.index(name):]) + (name,)
            raise EnvCycleError(cycle)
        raw = self._lookup(name)
        if raw is not None:
            if len(self._stack) >= MAX_NESTING:
                raise EnvResolveError(f"reference chain exceeds {MAX_NESTING} levels at {name!r}")
            self._stack.append(name)
            try:
                nodes, _ = _parse(raw, 0, 0, False, f"variable {name!r}")
                value = self.expand(nodes)
            finally:
                self._stack.pop()
            self._memo[name] = value
            return value
        if ref.default is not None:
            return self.expand(ref.default)
        raise MissingEnvKeyError(name, tuple(self._stack))

    @property
    def references(self) -> tuple[str, ...]:
        return tuple(self._seen)


def resolve_env(template: str, layers: Sequence[Mapping[str, str]] = ()) -> EnvResolution:
    """Expand ``template`` against ``layers`` (first layer defining a name wins).

    Raises ``TypeError`` for wrongly typed arguments, :class:`EnvLayerError` for
    an invalid layer name, :class:`EnvTemplateError` for malformed templates,
    :class:`EnvCycleError` for reference cycles and
    :class:`MissingEnvKeyError` for undefined names without a default.
    """
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    checked = _validate_layers(layers)
    nodes, _ = _parse(template, 0, 0, False, "template")
    expander = _Expander(checked)
    value = expander.expand(nodes)
    return EnvResolution(value=value, references=expander.references)
