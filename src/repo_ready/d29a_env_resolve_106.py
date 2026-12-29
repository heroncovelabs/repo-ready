"""Resolve layered environment variable templates (variant d29a-106).

A template is a string in which ``${NAME}`` is replaced by the value of
``NAME`` and ``${NAME:-default}`` by the value of ``NAME`` when it is set to a
non-empty string, or by ``default`` otherwise.  ``default`` may itself contain
references, nested to any depth.  Everything else, including a bare ``$NAME``
or a stray ``}``, is copied through literally.

Environment *layers* are sequences of mappings.  Layers are searched from the
last to the first, so a later layer overrides an earlier one.  A value found in
a layer is itself a template and is expanded in turn, which makes layered
templates composable.  Cycles through those values are detected and reported
with the full chain of names.

Errors are all subclasses of :class:`EnvResolveError` (a ``ValueError``).
Wrong argument *types* raise :class:`TypeError`.  Missing keys without a
default are collected across the whole template and reported together, sorted,
by :class:`MissingEnvKeyError`.  Messages never include variable values, since
those may be secrets.

The module is stdlib-only and performs no I/O and no ``os.environ`` access; the
caller supplies every layer explicitly.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "CyclicReferenceError",
    "DEFAULT_MAX_DEPTH",
    "DepthLimitError",
    "EnvResolution",
    "EnvResolveError",
    "MalformedTemplateError",
    "MissingEnvKeyError",
    "is_valid_env_name",
    "resolve_env_template",
]

DEFAULT_MAX_DEPTH = 64

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_OPEN = "${"


class EnvResolveError(ValueError):
    """Base class for every resolution failure raised by this module."""


class MalformedTemplateError(EnvResolveError):
    """A ``${`` opener is not a complete, well-formed reference.

    ``offset`` is the index of the offending ``${`` within the text that was
    being parsed (the template itself, or one layer value).
    """

    def __init__(self, message: str, offset: int) -> None:
        super().__init__(message)
        self.offset = offset


class CyclicReferenceError(EnvResolveError):
    """A variable's expansion refers back to itself.

    ``chain`` lists the names in resolution order, starting and ending with the
    name that closes the cycle, e.g. ``("A", "B", "A")``.
    """

    def __init__(self, chain: tuple[str, ...]) -> None:
        super().__init__("cyclic environment reference: " + " -> ".join(chain))
        self.chain = chain


class MissingEnvKeyError(EnvResolveError):
    """Required variables (no default) are absent from every layer.

    ``keys`` is the sorted, de-duplicated tuple of all such names.
    """

    def __init__(self, keys: tuple[str, ...]) -> None:
        super().__init__("missing environment keys: " + ", ".join(keys))
        self.keys = keys


class DepthLimitError(EnvResolveError):
    """Expansion nested deeper than the configured ``max_depth``."""

    def __init__(self, limit: int) -> None:
        super().__init__(f"environment template nesting exceeds max_depth={limit}")
        self.limit = limit


@dataclass(frozen=True)
class EnvResolution:
    """Result of :func:`resolve_env_template`.

    ``value`` is the fully expanded text.  ``referenced`` holds the sorted names
    whose value was taken from a layer; ``defaulted`` holds the sorted names
    that fell back to their ``:-`` default.
    """

    value: str
    referenced: tuple[str, ...]
    defaulted: tuple[str, ...]


def is_valid_env_name(name: object) -> bool:
    """Return ``True`` if ``name`` is a string shaped like an env variable name.

    Names match ``[A-Za-z_][A-Za-z0-9_]*``.  Non-strings return ``False``
    rather than raising.
    """
    return isinstance(name, str) and _NAME_RE.fullmatch(name) is not None


def resolve_env_template(
    template: str,
    layers: Sequence[Mapping[str, str]] = (),
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> EnvResolution:
    """Expand ``template`` against ``layers`` and return an :class:`EnvResolution`.

    Raises :class:`TypeError` for a non-string template, a layers argument that
    is not a list or tuple of mappings, non-string keys or values, or a
    non-integer ``max_depth``.  Raises :class:`ValueError` for an invalid
    variable name used as a key or as a reference.  Raises
    :class:`MalformedTemplateError`, :class:`CyclicReferenceError`,
    :class:`MissingEnvKeyError` or :class:`DepthLimitError` (all
    :class:`EnvResolveError`) on resolution failures.
    """
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    if not isinstance(layers, (list, tuple)):
        raise TypeError(f"layers must be a list or tuple, not {type(layers).__name__}")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError(f"max_depth must be int, not {type(max_depth).__name__}")
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")
    checked = _check_layers(layers)

    resolver = _Resolver(checked, max_depth)
    value = resolver.expand(template, (), 0)
    if resolver.missing:
        raise MissingEnvKeyError(tuple(sorted(resolver.missing)))
    return EnvResolution(
        value=value,
        referenced=tuple(sorted(resolver.referenced)),
        defaulted=tuple(sorted(resolver.defaulted)),
    )


def _check_layers(layers: Sequence[Mapping[str, str]]) -> tuple[dict[str, str], ...]:
    """Validate every record of every layer and copy them into plain dicts."""
    checked: list[dict[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layers[{index}] must be a mapping, not {type(layer).__name__}")
        copied: dict[str, str] = {}
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layers[{index}] key must be str, not {type(key).__name__}")
            if not is_valid_env_name(key):
                raise ValueError(f"layers[{index}] key is not a valid env name: {key!r}")
            if not isinstance(value, str):
                raise TypeError(
                    f"layers[{index}][{key!r}] value must be str, not {type(value).__name__}"
                )
            copied[key] = value
        checked.append(copied)
    return tuple(checked)


def _parse_reference(text: str, start: int) -> tuple[str, str | None, int]:
    """Parse the ``${...}`` reference opening at ``start``.

    Returns ``(name, default_or_None, index_after_closing_brace)``.  The default
    is returned as raw text; the caller expands it.
    """
    name_match = _NAME_RE.match(text, start + 2)
    if name_match is None:
        raise MalformedTemplateError(
            f"invalid or empty variable name at offset {start}", start
        )
    name = name_match.group(0)
    pos = name_match.end()
    if pos < len(text) and text[pos] == "}":
        return name, None, pos + 1
    if text.startswith(":-", pos):
        body = pos + 2
        level = 0
        scan = body
        while scan < len(text):
            if text.startswith(_OPEN, scan):
                level += 1
                scan += 2
            elif text[scan] == "}":
                if level == 0:
                    return name, text[body:scan], scan + 1
                level -= 1
                scan += 1
            else:
                scan += 1
        raise MalformedTemplateError(
            f"unterminated default for {name!r} at offset {start}", start
        )
    raise MalformedTemplateError(
        f"expected '}}' or ':-' after {name!r} at offset {start}", start
    )


class _Resolver:
    """Stateful expansion of one template; collects missing and used names."""

    def __init__(self, layers: tuple[dict[str, str], ...], max_depth: int) -> None:
        self._layers = layers
        self._max_depth = max_depth
        self.missing: set[str] = set()
        self.referenced: set[str] = set()
        self.defaulted: set[str] = set()

    def _lookup(self, name: str) -> str | None:
        for layer in reversed(self._layers):
            if name in layer:
                return layer[name]
        return None

    def expand(self, text: str, stack: tuple[str, ...], depth: int) -> str:
        if depth > self._max_depth:
            raise DepthLimitError(self._max_depth)
        out: list[str] = []
        pos = 0
        while True:
            opener = text.find(_OPEN, pos)
            if opener < 0:
                out.append(text[pos:])
                break
            out.append(text[pos:opener])
            name, default, pos = _parse_reference(text, opener)
            if name in stack:
                raise CyclicReferenceError((*stack, name)[stack.index(name):])
            value = self._lookup(name)
            if value:
                self.referenced.add(name)
                out.append(self.expand(value, (*stack, name), depth + 1))
            elif default is not None:
                self.defaulted.add(name)
                out.append(self.expand(default, stack, depth + 1))
            elif value is None:
                self.missing.add(name)
            else:
                # Present but empty, with no default: an empty expansion.
                self.referenced.add(name)
        return "".join(out)
