"""Resolve layered environment variable templates.

A template is a string that may contain references of the form

- ``${NAME}``           -- replaced by the value of ``NAME``; an error if unknown;
- ``${NAME:-default}``  -- replaced by the value of ``NAME``, or by ``default``
  when ``NAME`` is unknown or resolves to the empty string (POSIX ``:-``).

``default`` is literal text: it may not contain ``}`` and is not expanded
further.  A ``$`` that is not followed by ``{`` is ordinary text.

Layers are mappings ordered from highest to lowest priority: for every name,
the first layer that defines it supplies its template, and a template may
reference any other name visible in the merged view.  References are resolved
recursively; a reference cycle raises :class:`EnvCycleError` and a reference
to a name that is defined nowhere (and has no default) raises
:class:`EnvMissingKeyError`.  Errors name the keys involved but never their
values.

The module is pure standard library, performs no I/O and reads no
``os.environ``.  All public functions validate their arguments and raise
:class:`EnvResolveError` (a ``ValueError``) or ``TypeError`` for wrong types.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "MAX_DEPTH",
    "EnvCycleError",
    "EnvMissingKeyError",
    "EnvResolveError",
    "Reference",
    "parse_template",
    "resolve_env",
    "resolve_text",
    "is_valid_name",
]

MAX_DEPTH = 128
"""Maximum number of nested references followed while resolving one name."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_OPEN = "${"
_DEFAULT_SEP = ":-"


class EnvResolveError(ValueError):
    """Base error for invalid templates, layers or references."""


class EnvMissingKeyError(EnvResolveError):
    """A reference names a key that is not defined and has no default.

    ``key`` is the missing name and ``chain`` the names of the references
    followed from the top-level key down to the reference that failed.
    """

    def __init__(self, key: str, chain: tuple[str, ...]) -> None:
        self.key = key
        self.chain = chain
        path = " -> ".join(chain + (key,))
        super().__init__(f"missing environment key {key!r} (reference path: {path})")


class EnvCycleError(EnvResolveError):
    """A reference chain returns to a name that is already being resolved.

    ``cycle`` lists the names forming the loop, starting and ending with the
    repeated name (for example ``("A", "B", "A")``).
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cyclic environment reference: " + " -> ".join(cycle))


@dataclass(frozen=True)
class Reference:
    """A ``${NAME}`` or ``${NAME:-default}`` reference inside a template.

    ``default`` is ``None`` when the reference has no fallback.
    """

    name: str
    default: str | None = None


def is_valid_name(name: object) -> bool:
    """Return True when ``name`` is a string shaped like an environment variable name."""
    return isinstance(name, str) and _NAME_RE.fullmatch(name) is not None


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{what} must be a str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvResolveError(f"invalid environment key in {what}: {name!r}")
    return name


def parse_template(text: object) -> tuple[str | Reference, ...]:
    """Split ``text`` into literal ``str`` pieces and :class:`Reference` objects.

    Adjacent literal text is merged; an empty ``text`` gives an empty tuple.
    Raises :class:`EnvResolveError` for an unclosed ``${`` or a malformed
    reference body.
    """
    if not isinstance(text, str):
        raise TypeError(f"template must be a str, not {type(text).__name__}")
    parts: list[str | Reference] = []
    literal: list[str] = []
    pos = 0
    while True:
        start = text.find(_OPEN, pos)
        if start < 0:
            literal.append(text[pos:])
            break
        literal.append(text[pos:start])
        end = text.find("}", start + len(_OPEN))
        if end < 0:
            raise EnvResolveError(f"unclosed reference at offset {start}")
        body = text[start + len(_OPEN) : end]
        if _DEFAULT_SEP in body:
            name, default = body.split(_DEFAULT_SEP, 1)
            ref = Reference(_malformed_check(name, start), default)
        else:
            ref = Reference(_malformed_check(body, start), None)
        joined = "".join(literal)
        if joined:
            parts.append(joined)
        literal = []
        parts.append(ref)
        pos = end + 1
    joined = "".join(literal)
    if joined:
        parts.append(joined)
    return tuple(parts)


def _malformed_check(name: str, offset: int) -> str:
    if _NAME_RE.fullmatch(name) is None:
        raise EnvResolveError(f"malformed reference name at offset {offset}")
    return name


def _validate_layers(layers: object) -> list[Mapping[str, str]]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, not {type(layers).__name__}")
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            _check_name(key, f"layer {index} key")
            if not isinstance(value, str):
                raise TypeError(
                    f"layer {index} value for {key!r} must be a str, not {type(value).__name__}"
                )
        checked.append(layer)
    return checked


def _merged_view(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Return name -> template, where the earliest layer defining a name wins."""
    merged: dict[str, str] = {}
    for layer in layers:
        for key, value in layer.items():
            merged.setdefault(key, value)
    return merged


def resolve_env(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Resolve every name defined in ``layers`` and return them sorted by name.

    ``layers`` is ordered from highest to lowest priority; an empty sequence
    gives an empty dict.  Each name's template is resolved against the merged
    view of all layers.  Raises :class:`EnvCycleError`,
    :class:`EnvMissingKeyError` or :class:`EnvResolveError`; names are always
    processed in sorted order so the first error reported is deterministic.
    """
    checked = _validate_layers(layers)
    merged = _merged_view(checked)
    cache: dict[str, str] = {}
    for name in sorted(merged):
        _resolve_name(name, merged, cache, ())
    return {name: cache[name] for name in sorted(cache)}


def _resolve_name(
    name: str,
    merged: Mapping[str, str],
    cache: dict[str, str],
    chain: tuple[str, ...],
) -> str:
    if name in cache:
        return cache[name]
    if name in chain:
        idx = chain.index(name)
        raise EnvCycleError(chain[idx:] + (name,))
    if len(chain) >= MAX_DEPTH:
        raise EnvResolveError(f"reference depth exceeds {MAX_DEPTH} at {name!r}")
    value = _expand(merged[name], merged, cache, chain + (name,))
    cache[name] = value
    return value


def _expand(
    template: str,
    merged: Mapping[str, str],
    cache: dict[str, str],
    chain: tuple[str, ...],
) -> str:
    out: list[str] = []
    for piece in parse_template(template):
        if isinstance(piece, str):
            out.append(piece)
            continue
        if piece.name in merged:
            value = _resolve_name(piece.name, merged, cache, chain)
            if value == "" and piece.default is not None:
                value = piece.default
        elif piece.default is not None:
            value = piece.default
        else:
            raise EnvMissingKeyError(piece.name, chain)
        out.append(value)
    return "".join(out)


def resolve_text(text: str, values: Mapping[str, str]) -> str:
    """Expand references in ``text`` against already-resolved ``values``.

    Nothing is recursively expanded: each reference is looked up directly in
    ``values``.  Unknown names need a default, otherwise
    :class:`EnvMissingKeyError` is raised with an empty ``chain``.
    """
    if not isinstance(values, Mapping):
        raise TypeError(f"values must be a mapping, not {type(values).__name__}")
    for key, value in values.items():
        _check_name(key, "values key")
        if not isinstance(value, str):
            raise TypeError(f"value for {key!r} must be a str, not {type(value).__name__}")
    out: list[str] = []
    for piece in parse_template(text):
        if isinstance(piece, str):
            out.append(piece)
            continue
        if piece.name in values and values[piece.name] != "":
            out.append(values[piece.name])
        elif piece.default is not None:
            out.append(piece.default)
        else:
            raise EnvMissingKeyError(piece.name, ())
    return "".join(out)
