"""Resolve layered environment variable templates (variant d29a-216).

Templates use the shell-like forms ``${NAME}`` and ``${NAME:-DEFAULT}``:

- ``NAME`` must match ``[A-Za-z_][A-Za-z0-9_]*``.
- ``${NAME:-DEFAULT}`` yields the resolved value of ``NAME`` when it is set to a
  non-empty value, otherwise the resolved ``DEFAULT``.  ``DEFAULT`` may itself
  contain references, including nested ``${...}`` forms.
- ``${NAME}`` yields the value of ``NAME`` (an empty value is returned as-is)
  and raises :class:`MissingVariableError` when ``NAME`` is defined in no layer.
- A ``$`` that is not followed by ``{`` is literal text.  A stray ``}`` outside
  a reference is literal text too.

Layers are ordered mappings, highest precedence first.  A name is looked up in
the first layer that defines it; the value found there is itself a template and
is expanded recursively.  Cycles (``A -> B -> A``) raise
:class:`EnvCycleError`; malformed templates or names raise
:class:`EnvResolveError`.  Nothing is read from ``os.environ``; the module is
pure standard library and never executes or imports user content.

Errors are documented as follows: wrong argument types raise :class:`TypeError`,
and every content problem (bad name, unterminated reference, cycle, missing key,
excessive nesting) raises a subclass of :class:`EnvResolveError`, which is a
:class:`ValueError`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "MAX_DEPTH",
    "EnvCycleError",
    "EnvEntry",
    "EnvResolveError",
    "MissingVariableError",
    "resolve_env",
    "resolve_template",
    "variable_names",
]

MAX_DEPTH = 32
"""Maximum number of nested name expansions before resolution is refused."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DEFAULT_OP = ":-"


class EnvResolveError(ValueError):
    """Base error for malformed templates, names, layers or unresolvable keys."""


class EnvCycleError(EnvResolveError):
    """A variable expands to itself. ``chain`` lists the names, cycle closed."""

    def __init__(self, chain: tuple[str, ...]) -> None:
        self.chain = chain
        super().__init__("cyclic environment reference: " + " -> ".join(chain))


class MissingVariableError(EnvResolveError):
    """A required name is defined in no layer.

    ``name`` is the missing key; ``chain`` lists the names being expanded when
    the lookup failed (outermost first), which gives the diagnostic path.
    """

    def __init__(self, name: str, chain: tuple[str, ...]) -> None:
        self.name = name
        self.chain = chain
        path = " -> ".join((*chain, name)) if chain else name
        super().__init__(f"missing environment variable {name!r} (path: {path})")


@dataclass(frozen=True)
class EnvEntry:
    """A resolved environment variable: ``key`` and its fully expanded ``value``."""

    key: str
    value: str


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[object, ...] | None  # parsed nodes; None means no default


# ---------------------------------------------------------------- validation


def _check_layers(layers: object) -> Sequence[Mapping[str, str]]:
    if not isinstance(layers, Sequence) or isinstance(layers, (str, bytes, bytearray)):
        raise TypeError("layers must be a sequence of mappings")
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layer {index} key must be str, not {type(key).__name__}")
            if _NAME_RE.fullmatch(key) is None:
                raise EnvResolveError(f"layer {index} has invalid variable name {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"layer {index} value for {key!r} must be str, not {type(value).__name__}")
    return layers


def _check_template(template: object) -> str:
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    return template


def _check_name(name: object) -> str:
    if not isinstance(name, str):
        raise TypeError(f"variable name must be str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvResolveError(f"invalid variable name {name!r}")
    return name


# ------------------------------------------------------------------ parsing


def _parse_nodes(text: str, pos: int, nested: bool) -> tuple[tuple[object, ...], int]:
    """Parse literal text and references from ``pos``.

    When ``nested`` is true, parsing stops before an unmatched ``}`` so that the
    caller can close a default; otherwise a ``}`` is literal text.
    """
    nodes: list[object] = []
    buf: list[str] = []
    while pos < len(text):
        char = text[pos]
        if char == "}" and nested:
            break
        if text.startswith("${", pos):
            if buf:
                nodes.append("".join(buf))
                buf = []
            ref, pos = _parse_ref(text, pos + 2)
            nodes.append(ref)
            continue
        buf.append(char)
        pos += 1
    if buf:
        nodes.append("".join(buf))
    return tuple(nodes), pos


def _parse_ref(text: str, pos: int) -> tuple[_Ref, int]:
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise EnvResolveError(f"malformed reference at offset {pos - 2}: expected a variable name after '${{'")
    name = match.group()
    pos = match.end()
    if text.startswith("}", pos):
        return _Ref(name, None), pos + 1
    if text.startswith(_DEFAULT_OP, pos):
        default, pos = _parse_nodes(text, pos + len(_DEFAULT_OP), nested=True)
        if not text.startswith("}", pos):
            raise EnvResolveError(f"unterminated reference for {name!r} at offset {pos - 2}")
        return _Ref(name, default), pos + 1
    raise EnvResolveError(f"malformed reference for {name!r} at offset {pos}: expected '}}' or ':-'")


def _parse(text: str) -> tuple[object, ...]:
    nodes, _ = _parse_nodes(text, 0, nested=False)
    return nodes


def variable_names(template: str) -> tuple[str, ...]:
    """Return the distinct names referenced by ``template``, in first-seen order.

    Names inside defaults are included.  Raises :class:`TypeError` for a
    non-``str`` template and :class:`EnvResolveError` for a malformed one.
    """
    _check_template(template)
    seen: dict[str, None] = {}

    def walk(nodes: tuple[object, ...]) -> None:
        for node in nodes:
            if isinstance(node, _Ref):
                seen.setdefault(node.name, None)
                if node.default is not None:
                    walk(node.default)

    walk(_parse(template))
    return tuple(seen)


# ---------------------------------------------------------------- expansion


def _lookup(name: str, layers: Sequence[Mapping[str, str]]) -> str | None:
    for layer in layers:
        if name in layer:
            return layer[name]
    return None


def _expand_nodes(nodes: tuple[object, ...], layers: Sequence[Mapping[str, str]], chain: tuple[str, ...]) -> str:
    parts: list[str] = []
    for node in nodes:
        if isinstance(node, str):
            parts.append(node)
        else:
            assert isinstance(node, _Ref)
            parts.append(_expand_ref(node, layers, chain))
    return "".join(parts)


def _expand_ref(ref: _Ref, layers: Sequence[Mapping[str, str]], chain: tuple[str, ...]) -> str:
    if ref.name in chain:
        raise EnvCycleError((*chain[chain.index(ref.name) :], ref.name))
    value = _lookup(ref.name, layers)
    if value is not None and (value != "" or ref.default is None):
        if len(chain) >= MAX_DEPTH:
            raise EnvResolveError(f"environment references nested deeper than {MAX_DEPTH}")
        try:
            nodes = _parse(value)
        except EnvResolveError as exc:
            raise EnvResolveError(f"invalid template for variable {ref.name!r}: {exc}") from None
        return _expand_nodes(nodes, layers, (*chain, ref.name))
    if ref.default is not None:
        return _expand_nodes(ref.default, layers, chain)
    raise MissingVariableError(ref.name, chain)


def resolve_template(template: str, layers: Sequence[Mapping[str, str]]) -> str:
    """Expand ``template`` against ``layers`` (highest precedence first).

    Raises :class:`MissingVariableError` for an undefined reference without a
    default, :class:`EnvCycleError` for cyclic definitions, and
    :class:`EnvResolveError` for malformed input.
    """
    _check_template(template)
    checked = _check_layers(layers)
    return _expand_nodes(_parse(template), checked, ())


def resolve_env(layers: Sequence[Mapping[str, str]]) -> tuple[EnvEntry, ...]:
    """Resolve every variable defined in ``layers`` and return them sorted by key.

    Each key is taken from the first layer that defines it and expanded as a
    template.  Errors from any key propagate; the result is deterministic.
    """
    checked = _check_layers(layers)
    keys = sorted({key for layer in checked for key in layer})
    return tuple(EnvEntry(key, resolve_template(_lookup_raw(key, checked), checked)) for key in keys)


def _lookup_raw(key: str, layers: Sequence[Mapping[str, str]]) -> str:
    value = _lookup(key, layers)
    assert value is not None
    return value
