"""Resolve layered environment variable templates (variant d29a-116).

A template is plain text containing references of the form ``${NAME}`` or
``${NAME:-default}``.  Values are looked up in an ordered sequence of layers
(mappings of name to template text).  Later layers take precedence over earlier
ones, so ``layers[-1]`` is the highest-priority layer.

Semantics:

- A reference resolves to the value of ``NAME`` in the highest-priority layer
  that defines it.  A value that is the empty string counts as unset, following
  shell ``:-`` semantics, so the default (when given) is used instead.
- A resolved value is itself a template and is expanded recursively, so layers
  may reference each other.  A reference that leads back to a name already being
  expanded raises :class:`EnvCycleError` with the chain of names.
- ``${NAME:-default}`` uses ``default`` when ``NAME`` is unset or empty.  The
  default may contain further references.  ``${NAME}`` without a default raises
  :class:`MissingEnvKeyError` (carrying the key and the reference chain) when no
  layer defines ``NAME``.
- Text that is not part of a reference, including a ``$`` not followed by ``{``,
  is copied unchanged.

Validation is strict: argument types are checked, every layer record (name and
value) is validated even when it cannot affect the result, and every layer value
is parsed up front so syntax errors are reported regardless of use.  Cycles and
missing keys are only reported for references that are actually expanded.

The module uses only the standard library and performs no I/O.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "EnvCycleError",
    "EnvLayerError",
    "EnvResolveError",
    "EnvTemplateSyntaxError",
    "MissingEnvKeyError",
    "ResolvedEnv",
    "resolve_env_template",
]

DEFAULT_MAX_DEPTH = 64

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(Exception):
    """Base class for all environment template resolution failures."""


class EnvTemplateSyntaxError(EnvResolveError, ValueError):
    """A template or layer value is malformed (bad reference or unterminated)."""


class EnvLayerError(EnvResolveError, ValueError):
    """A layer record is malformed (for example an invalid variable name)."""


class EnvCycleError(EnvResolveError):
    """Expanding a reference led back to a name that is already being expanded.

    ``chain`` lists the names from the outermost reference to the repeated one.
    """

    def __init__(self, chain: tuple[str, ...]) -> None:
        self.chain = chain
        super().__init__("cyclic environment reference: " + " -> ".join(chain))


class MissingEnvKeyError(EnvResolveError):
    """A reference without a default names a key that no layer defines.

    ``key`` is the missing name and ``chain`` the names being expanded when it
    was found (empty for a reference in the top-level template).
    """

    def __init__(self, key: str, chain: tuple[str, ...]) -> None:
        self.key = key
        self.chain = chain
        where = (" (referenced via " + " -> ".join(chain) + ")") if chain else ""
        super().__init__(f"missing environment key {key!r}{where}")


@dataclass(frozen=True)
class ResolvedEnv:
    """Result of :func:`resolve_env_template`.

    ``value`` is the fully expanded text.  ``referenced`` lists every name whose
    value was looked up, and ``used_defaults`` the names whose default was applied.
    Both are sorted and de-duplicated.
    """

    value: str
    referenced: tuple[str, ...]
    used_defaults: tuple[str, ...]


@dataclass(frozen=True)
class _Lit:
    text: str


@dataclass(frozen=True)
class _Ref:
    name: str
    default: "tuple[_Node, ...] | None"


_Node = Union[_Lit, _Ref]


def _parse(text: str, label: str) -> tuple[_Node, ...]:
    """Parse ``text`` into literal and reference nodes.

    ``label`` names the source (the template or a variable) for error messages.
    """
    nodes, pos = _parse_seq(text, 0, label, in_default=False)
    if pos != len(text):  # pragma: no cover - top-level parse stops only at end
        raise EnvTemplateSyntaxError(f"unexpected '}}' at offset {pos} in {label}")
    return nodes


def _parse_seq(
    text: str, pos: int, label: str, in_default: bool
) -> tuple[tuple[_Node, ...], int]:
    nodes: list[_Node] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            nodes.append(_Lit("".join(buf)))
            buf.clear()

    while pos < len(text):
        char = text[pos]
        if char == "}" and in_default:
            flush()
            return tuple(nodes), pos
        if text.startswith("${", pos):
            flush()
            ref, pos = _parse_ref(text, pos, label)
            nodes.append(ref)
            continue
        buf.append(char)
        pos += 1
    flush()
    if in_default:
        raise EnvTemplateSyntaxError(f"unterminated '${{...:-' reference in {label}")
    return tuple(nodes), pos


def _parse_ref(text: str, pos: int, label: str) -> tuple[_Ref, int]:
    """Parse the reference starting at ``text[pos:]`` (which begins with ``${``)."""
    start = pos
    match = _NAME_RE.match(text, pos + 2)
    if match is None:
        raise EnvTemplateSyntaxError(
            f"invalid reference at offset {start} in {label}: expected a variable name after '${{'"
        )
    name = match.group(0)
    pos = match.end()
    if pos < len(text) and text[pos] == "}":
        return _Ref(name, None), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse_seq(text, pos + 2, label, in_default=True)
        # _parse_seq stopped on the closing '}' of this reference.
        return _Ref(name, default), pos + 1
    raise EnvTemplateSyntaxError(
        f"unterminated or malformed reference {name!r} at offset {start} in {label}"
    )


def _check_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    return value


def _check_layers(layers: object) -> tuple[dict[str, str], ...]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(
            f"layers must be a sequence of mappings, not {type(layers).__name__}"
        )
    checked: list[dict[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(
                f"layers[{index}] must be a mapping, not {type(layer).__name__}"
            )
        record: dict[str, str] = {}
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"layers[{index}] keys must be str, not {type(key).__name__}"
                )
            if _NAME_RE.fullmatch(key) is None:
                raise EnvLayerError(f"layers[{index}] has invalid variable name {key!r}")
            if not isinstance(value, str):
                raise TypeError(
                    f"layers[{index}][{key!r}] must be str, not {type(value).__name__}"
                )
            try:
                _parse(value, f"layers[{index}][{key!r}]")
            except EnvTemplateSyntaxError as exc:
                raise EnvTemplateSyntaxError(str(exc)) from None
            record[key] = value
        checked.append(record)
    return tuple(checked)


class _Resolver:
    def __init__(self, layers: tuple[dict[str, str], ...], max_depth: int) -> None:
        self._layers = layers
        self._max_depth = max_depth
        self.referenced: set[str] = set()
        self.used_defaults: set[str] = set()

    def _lookup(self, name: str) -> str | None:
        for layer in reversed(self._layers):
            if name in layer:
                return layer[name]
        return None

    def expand(self, nodes: tuple[_Node, ...], chain: tuple[str, ...]) -> str:
        if len(chain) > self._max_depth:
            raise EnvResolveError(
                f"reference depth exceeds max_depth={self._max_depth}: "
                + " -> ".join(chain)
            )
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, _Lit):
                parts.append(node.text)
            else:
                parts.append(self._expand_ref(node, chain))
        return "".join(parts)

    def _expand_ref(self, ref: _Ref, chain: tuple[str, ...]) -> str:
        if ref.name in chain:
            raise EnvCycleError(chain[chain.index(ref.name):] + (ref.name,))
        inner = chain + (ref.name,)
        self.referenced.add(ref.name)
        value = self._lookup(ref.name)
        if value:
            nodes = _parse(value, f"variable {ref.name!r}")
            return self.expand(nodes, inner)
        if ref.default is not None:
            self.used_defaults.add(ref.name)
            return self.expand(ref.default, inner)
        if value is not None:
            return ""
        raise MissingEnvKeyError(ref.name, chain)


def resolve_env_template(
    template: str,
    layers: Sequence[Mapping[str, str]],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> ResolvedEnv:
    """Expand ``template`` against ``layers`` and return a :class:`ResolvedEnv`.

    ``layers`` is a sequence of mappings ordered from lowest to highest priority;
    it may be empty.  ``max_depth`` bounds how many nested references may be
    expanded at once and must be a positive integer.

    Raises ``TypeError`` for wrongly typed arguments, :class:`EnvLayerError` for
    an invalid layer record, :class:`EnvTemplateSyntaxError` for malformed text,
    :class:`EnvCycleError` for cyclic references, :class:`MissingEnvKeyError` for
    a reference that has no value and no default, and :class:`EnvResolveError`
    when ``max_depth`` is exceeded.
    """
    _check_str(template, "template")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError(f"max_depth must be int, not {type(max_depth).__name__}")
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, not {max_depth}")
    checked = _check_layers(layers)
    nodes = _parse(template, "template")
    resolver = _Resolver(checked, max_depth)
    value = resolver.expand(nodes, ())
    return ResolvedEnv(
        value=value,
        referenced=tuple(sorted(resolver.referenced)),
        used_defaults=tuple(sorted(resolver.used_defaults)),
    )
