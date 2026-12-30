"""Resolve layered environment variable templates such as ``${VAR:-default}``.

Syntax (parsed once per template, never evaluated as code):

- ``${NAME}`` expands to the value of ``NAME``; the key must be defined.
- ``${NAME:-fallback}`` expands to the value of ``NAME`` when it is defined and
  non-empty, otherwise to ``fallback``.  ``fallback`` is itself a template, so
  it may contain further references.  It ends at the first unnested ``}``.
- ``$`` not followed by ``{`` and ``}`` outside a reference are literal text.

Environment values are templates too, which is what makes the layers
"layered": ``{"A": "${B}/x", "B": "root"}`` resolves ``A`` to ``root/x``.
Values are expanded lazily, only when referenced.

Errors (all subclasses of :class:`EnvResolveError`, itself a ``ValueError``):

- :class:`EnvSyntaxError` for malformed templates or values that are expanded;
- :class:`EnvMissingKeyError` listing every undefined key without a fallback;
- :class:`EnvCycleError` carrying the chain of keys that refer back to each other;
- :class:`EnvLimitError` when nesting depth or the expansion budget is exceeded.

Invalid arguments raise ``TypeError`` (wrong type) or ``ValueError`` (wrong
content).  All diagnostics are deterministic: key tuples are sorted and unique.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "DEFAULT_MAX_EXPANSIONS",
    "EnvCycleError",
    "EnvLimitError",
    "EnvMissingKeyError",
    "EnvResolution",
    "EnvResolveError",
    "EnvSyntaxError",
    "merge_env_layers",
    "resolve_env",
    "resolve_env_layers",
    "validate_env_name",
]

DEFAULT_MAX_DEPTH = 32
DEFAULT_MAX_EXPANSIONS = 10_000

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for every resolution failure raised by this module."""


class EnvSyntaxError(EnvResolveError):
    """A template or environment value is malformed."""


class EnvMissingKeyError(EnvResolveError):
    """One or more referenced keys are undefined and have no fallback.

    ``missing`` is the sorted, de-duplicated tuple of those key names.
    """

    def __init__(self, missing: tuple[str, ...]) -> None:
        self.missing = missing
        super().__init__("missing environment keys: " + ", ".join(missing))


class EnvCycleError(EnvResolveError):
    """Expansion revisits a key that is still being expanded.

    ``cycle`` is the chain of keys, starting and ending with the repeated key.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cyclic environment reference: " + " -> ".join(cycle))


class EnvLimitError(EnvResolveError):
    """Nesting depth or total expansion count exceeded the configured limit."""


@dataclass(frozen=True)
class EnvResolution:
    """Result of :func:`resolve_env`.

    ``value`` is the fully expanded text; ``used_keys`` is the sorted, unique
    tuple of environment keys whose values were read during expansion.
    """

    value: str
    used_keys: tuple[str, ...]


# AST nodes: a literal string, or a reference with an optional fallback template.
_Literal = str


@dataclass(frozen=True)
class _Ref:
    name: str
    fallback: tuple["_Node", ...] | None


_Node = Union[_Literal, _Ref]


def validate_env_name(name: object) -> str:
    """Return ``name`` if it is a valid ``[A-Za-z_][A-Za-z0-9_]*`` identifier.

    Raises ``TypeError`` for non-``str`` values and ``ValueError`` otherwise.
    """
    if type(name) is not str:
        raise TypeError(f"environment key must be str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise ValueError(f"invalid environment key name: {name!r}")
    return name


def _validate_env(env: object, what: str) -> dict[str, str]:
    """Check every key and value of a mapping and return a plain ``dict`` copy."""
    if not isinstance(env, Mapping):
        raise TypeError(f"{what} must be a Mapping, not {type(env).__name__}")
    checked: dict[str, str] = {}
    for key, value in env.items():
        validate_env_name(key)
        if type(value) is not str:
            raise TypeError(
                f"value for {key!r} in {what} must be str, not {type(value).__name__}"
            )
        checked[key] = value
    return checked


def _validate_limit(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def merge_env_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Merge environment layers; later layers override earlier ones.

    Every layer is validated before merging.  The result is a new ``dict``.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a Sequence of Mappings, not {type(layers).__name__}")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        merged.update(_validate_env(layer, f"layer {index}"))
    return merged


def _parse(text: str, pos: int, in_fallback: bool) -> tuple[tuple[_Node, ...], int]:
    """Parse nodes from ``pos``; stop at end of text or, in a fallback, at ``}``."""
    nodes: list[_Node] = []
    literal: list[str] = []

    def flush() -> None:
        if literal:
            nodes.append("".join(literal))
            literal.clear()

    length = len(text)
    while pos < length:
        char = text[pos]
        if char == "}" and in_fallback:
            flush()
            return tuple(nodes), pos
        if char == "$" and text.startswith("{", pos + 1):
            flush()
            ref, pos = _parse_ref(text, pos + 2)
            nodes.append(ref)
            continue
        literal.append(char)
        pos += 1
    flush()
    if in_fallback:
        raise EnvSyntaxError(f"unterminated '${{' reference in {text!r}")
    return tuple(nodes), pos


def _parse_ref(text: str, pos: int) -> tuple[_Ref, int]:
    """Parse the body of ``${...}`` starting just after ``${``."""
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise EnvSyntaxError(f"expected a variable name after '${{' at offset {pos} in {text!r}")
    name = match.group(0)
    pos = match.end()
    if text.startswith("}", pos):
        return _Ref(name, None), pos + 1
    if text.startswith(":-", pos):
        fallback, end = _parse(text, pos + 2, in_fallback=True)
        # _parse stops only at an unnested '}' inside a fallback, so `end` is that brace.
        return _Ref(name, fallback), end + 1
    raise EnvSyntaxError(f"expected '}}' or ':-' after variable {name!r} in {text!r}")


class _Expander:
    """Evaluates parsed templates against one environment, collecting diagnostics."""

    def __init__(self, env: dict[str, str], max_depth: int, max_expansions: int) -> None:
        self._env = env
        self._max_depth = max_depth
        self._budget = max_expansions
        self._stack: list[str] = []
        self._used: set[str] = set()
        self._missing: set[str] = set()

    def finish(self, nodes: tuple[_Node, ...]) -> str:
        value = self._render(nodes)
        if self._missing:
            raise EnvMissingKeyError(tuple(sorted(self._missing)))
        return value

    @property
    def used_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._used))

    def _render(self, nodes: tuple[_Node, ...]) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, str):
                parts.append(node)
            else:
                parts.append(self._expand_ref(node))
        return "".join(parts)

    def _expand_ref(self, ref: _Ref) -> str:
        self._budget -= 1
        if self._budget < 0:
            raise EnvLimitError("expansion budget exceeded; template is too large or repetitive")
        name = ref.name
        if name in self._stack:
            start = self._stack.index(name)
            raise EnvCycleError(tuple(self._stack[start:]) + (name,))
        self._used.add(name)
        raw = self._env.get(name)
        if raw is not None and raw != "":
            return self._expand_value(name, raw)
        if ref.fallback is not None:
            # A fallback is not the value of `name`, so it is not pushed on the cycle stack.
            return self._render(ref.fallback)
        if raw is not None:
            return ""
        self._missing.add(name)
        return ""

    def _expand_value(self, name: str, raw: str) -> str:
        nodes, _ = _parse(raw, 0, in_fallback=False)
        return self._render_nested(name, nodes)

    def _render_nested(self, name: str, nodes: tuple[_Node, ...]) -> str:
        if len(self._stack) + 1 > self._max_depth:
            raise EnvLimitError(f"nesting depth exceeds {self._max_depth} at {name!r}")
        self._stack.append(name)
        try:
            return self._render(nodes)
        finally:
            self._stack.pop()


def resolve_env(
    template: str,
    env: Mapping[str, str],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_expansions: int = DEFAULT_MAX_EXPANSIONS,
) -> EnvResolution:
    """Expand ``template`` against ``env`` and return an :class:`EnvResolution`.

    ``env`` is validated in full: every key must be a valid name and every value
    a ``str``.  Raises :class:`EnvSyntaxError`, :class:`EnvMissingKeyError`,
    :class:`EnvCycleError` or :class:`EnvLimitError` on failure.
    """
    if type(template) is not str:
        raise TypeError(f"template must be str, not {type(template).__name__}")
    checked = _validate_env(env, "env")
    _validate_limit(max_depth, "max_depth")
    _validate_limit(max_expansions, "max_expansions")
    nodes, _ = _parse(template, 0, in_fallback=False)
    expander = _Expander(checked, max_depth, max_expansions)
    value = expander.finish(nodes)
    return EnvResolution(value=value, used_keys=expander.used_keys)


def resolve_env_layers(
    template: str,
    layers: Sequence[Mapping[str, str]],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
    max_expansions: int = DEFAULT_MAX_EXPANSIONS,
) -> EnvResolution:
    """Merge ``layers`` (later wins) and resolve ``template`` against the result."""
    return resolve_env(
        template,
        merge_env_layers(layers),
        max_depth=max_depth,
        max_expansions=max_expansions,
    )
