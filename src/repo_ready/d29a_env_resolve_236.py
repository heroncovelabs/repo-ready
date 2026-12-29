"""Resolve layered environment variable templates with ``${VAR:-default}`` syntax.

A *template* is a string that may contain:

- ``${NAME}`` - replaced by the value of ``NAME``; missing ``NAME`` is an error;
- ``${NAME:-default}`` - replaced by the value of ``NAME`` when it is set and
  non-empty, otherwise by ``default`` (which may itself contain references);
- ``$$`` - a literal ``$``.

Any other ``$`` is literal, so ``$NAME`` (without braces) is left untouched.

Resolution works on two sources of values:

- *templates*: a mapping of key -> template string.  Keys are resolved in
  sorted order and may reference each other;
- *layers*: a sequence of plain ``str -> str`` mappings, searched in order
  (the first layer defining a name wins).  Layer values are used verbatim and
  are never expanded.

A name referenced by a template is looked up in the templates first, then in
the layers.  Reference cycles among templates (including self references, also
inside defaults) are detected statically, before any value is rendered, so the
outcome never depends on which variables happen to be set.  Missing names are
collected across all templates and reported together, sorted, in one
:class:`EnvMissingKeyError`.

The module is stdlib-only, never reads ``os.environ`` and never mutates its
inputs.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "MAX_NESTING",
    "EnvCycleError",
    "EnvMissingKeyError",
    "EnvResolution",
    "EnvResolveError",
    "EnvTemplateSyntaxError",
    "parse_template",
    "resolve_env",
    "resolve_template",
]

MAX_NESTING = 64
"""Maximum reference nesting (template chains and nested defaults)."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for every error raised while resolving templates."""


class EnvTemplateSyntaxError(EnvResolveError):
    """A template is malformed, e.g. an unterminated ``${`` or a bad name."""

    def __init__(self, message: str, key: str | None = None) -> None:
        self.key = key
        where = f" in template {key!r}" if key is not None else ""
        super().__init__(f"{message}{where}")


class EnvCycleError(EnvResolveError):
    """Templates reference each other in a cycle.

    ``cycle`` is the reference path, starting and ending with the same key.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("circular environment reference: " + " -> ".join(cycle))


class EnvMissingKeyError(EnvResolveError):
    """Referenced variables are unset and have no default.

    ``missing`` holds the sorted, de-duplicated unset names and ``references``
    the sorted ``(template_key, variable)`` pairs that need them.
    """

    def __init__(self, references: tuple[tuple[str, str], ...]) -> None:
        self.references = references
        self.missing = tuple(sorted({var for _, var in references}))
        details = ", ".join(f"{key} needs {var}" for key, var in references)
        super().__init__(f"missing environment variables: {details}")


@dataclass(frozen=True)
class EnvResolution:
    """Resolved values, sorted by key.

    ``values`` is a tuple of ``(key, resolved_value)`` pairs in ascending key
    order, so two resolutions of the same input compare equal.
    """

    values: tuple[tuple[str, str], ...]

    def as_dict(self) -> dict[str, str]:
        """Return the resolved values as a new ``dict`` (in key order)."""
        return dict(self.values)

    def __getitem__(self, key: str) -> str:
        for name, value in self.values:
            if name == key:
                return value
        raise KeyError(key)


@dataclass(frozen=True)
class Literal:
    """Plain text inside a template."""

    text: str


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when no ``:-`` default was given, otherwise the
    parsed segments of the default.
    """

    name: str
    default: tuple[Segment, ...] | None


Segment = Union[Literal, Reference]


def _check_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    return value


def _check_name(name: object, what: str) -> str:
    _check_str(name, what)
    if _NAME_RE.fullmatch(name) is None:
        raise EnvResolveError(f"{what} is not a valid variable name: {name!r}")
    return name


def parse_template(text: str, key: str | None = None) -> tuple[Segment, ...]:
    """Parse ``text`` into literal and reference segments.

    Raises :class:`TypeError` when ``text`` is not a ``str`` and
    :class:`EnvTemplateSyntaxError` for malformed references or excessive
    nesting.  ``key`` is only used to label error messages.
    """
    _check_str(text, "template")
    if key is not None:
        _check_str(key, "key")
    segments, _ = _parse(text, 0, nested=False, depth=0, key=key)
    return segments


def _parse(
    text: str, pos: int, *, nested: bool, depth: int, key: str | None
) -> tuple[tuple[Segment, ...], int]:
    if depth > MAX_NESTING:
        raise EnvTemplateSyntaxError(f"references nested deeper than {MAX_NESTING}", key)
    segments: list[Segment] = []
    buf: list[str] = []
    i = pos
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "}" and nested:
            break
        if ch == "$" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "$":
                buf.append("$")
                i += 2
                continue
            if nxt == "{":
                if buf:
                    segments.append(Literal("".join(buf)))
                    buf = []
                ref, i = _parse_reference(text, i + 2, depth=depth, key=key)
                segments.append(ref)
                continue
        buf.append(ch)
        i += 1
    if nested and i >= n:
        raise EnvTemplateSyntaxError("unterminated '${' reference", key)
    if buf:
        segments.append(Literal("".join(buf)))
    return tuple(segments), i


def _parse_reference(text: str, pos: int, *, depth: int, key: str | None) -> tuple[Reference, int]:
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise EnvTemplateSyntaxError(f"invalid variable name at offset {pos}", key)
    name = match.group(0)
    end = match.end()
    if text.startswith("}", end):
        return Reference(name, None), end + 1
    if text.startswith(":-", end):
        default, close = _parse(text, end + 2, nested=True, depth=depth + 1, key=key)
        # ``_parse`` stops on the unescaped '}' that closes this reference.
        return Reference(name, default), close + 1
    raise EnvTemplateSyntaxError(f"expected '}}' or ':-' after {name!r}", key)


def _references(segments: Sequence[Segment]) -> list[str]:
    """Return every variable name referenced, including inside defaults."""
    names: list[str] = []
    for seg in segments:
        if isinstance(seg, Reference):
            names.append(seg.name)
            if seg.default is not None:
                names.extend(_references(seg.default))
    return names


def _find_cycle(graph: dict[str, list[str]]) -> tuple[str, ...] | None:
    """Return the first cycle found by a sorted depth-first walk, if any."""
    done: set[str] = set()
    for root in sorted(graph):
        if root in done:
            continue
        path: list[str] = [root]
        position: dict[str, int] = {root: 0}
        stack = [iter(sorted(set(graph[root])))]
        while stack:
            nxt = next(stack[-1], None)
            if nxt is None:
                stack.pop()
                finished = path.pop()
                del position[finished]
                done.add(finished)
                continue
            if nxt in position:
                return tuple(path[position[nxt]:]) + (nxt,)
            if nxt in done:
                continue
            position[nxt] = len(path)
            path.append(nxt)
            stack.append(iter(sorted(set(graph[nxt]))))
    return None


def _validate_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if layers is None:
        return ()
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, not {type(layers).__name__}")
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layers[{index}] must be a mapping, not {type(layer).__name__}")
        for name, value in layer.items():
            _check_name(name, f"layers[{index}] key")
            _check_str(value, f"layers[{index}][{name!r}] value")
        checked.append(layer)
    return tuple(checked)


def _validate_templates(templates: object) -> dict[str, str]:
    if not isinstance(templates, Mapping):
        raise TypeError(f"templates must be a mapping, not {type(templates).__name__}")
    checked: dict[str, str] = {}
    for name, text in templates.items():
        _check_name(name, "template key")
        _check_str(text, f"template {name!r}")
        checked[name] = text
    return checked


class _Renderer:
    def __init__(
        self,
        parsed: Mapping[str, tuple[Segment, ...]],
        layers: tuple[Mapping[str, str], ...],
    ) -> None:
        self._parsed = parsed
        self._layers = layers
        self._cache: dict[str, str] = {}
        self._missing: set[tuple[str, str]] = set()

    @property
    def missing(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted(self._missing))

    def key_value(self, key: str, depth: int) -> str:
        if key not in self._cache:
            self._cache[key] = self._render(self._parsed[key], key, depth + 1)
        return self._cache[key]

    def _render(self, segments: Sequence[Segment], owner: str, depth: int) -> str:
        if depth > MAX_NESTING:
            raise EnvResolveError(f"references nested deeper than {MAX_NESTING}")
        out: list[str] = []
        for seg in segments:
            if isinstance(seg, Literal):
                out.append(seg.text)
                continue
            value = self._lookup(seg.name, depth)
            if seg.default is not None and not value:
                out.append(self._render(seg.default, owner, depth + 1))
            elif value is None:
                self._missing.add((owner, seg.name))
            else:
                out.append(value)
        return "".join(out)

    def _lookup(self, name: str, depth: int) -> str | None:
        if name in self._parsed:
            return self.key_value(name, depth)
        for layer in self._layers:
            if name in layer:
                return layer[name]
        return None


def resolve_env(
    templates: Mapping[str, str] | None = None,
    layers: Sequence[Mapping[str, str]] | None = None,
) -> EnvResolution:
    """Resolve every template in ``templates`` against ``layers``.

    ``None`` means "not given" for either argument.  Raises :class:`TypeError`
    for values of the wrong type, :class:`EnvResolveError` for invalid names,
    :class:`EnvTemplateSyntaxError` for malformed templates,
    :class:`EnvCycleError` for reference cycles and :class:`EnvMissingKeyError`
    when referenced variables are unset and have no default.
    """
    raw = {} if templates is None else _validate_templates(templates)
    layer_maps = _validate_layers(layers)
    parsed = {key: parse_template(text, key) for key, text in sorted(raw.items())}
    graph = {key: _references(segments) for key, segments in parsed.items()}
    cycle = _find_cycle({k: [n for n in v if n in parsed] for k, v in graph.items()})
    if cycle is not None:
        raise EnvCycleError(cycle)
    renderer = _Renderer(parsed, layer_maps)
    values = tuple((key, renderer.key_value(key, 0)) for key in sorted(parsed))
    if renderer.missing:
        raise EnvMissingKeyError(renderer.missing)
    return EnvResolution(values)


def resolve_template(template: str, layers: Sequence[Mapping[str, str]] | None = None) -> str:
    """Resolve a single template string against ``layers`` and return the text.

    Errors match :func:`resolve_env`; missing names are reported under the key
    ``"<template>"``.
    """
    _check_str(template, "template")
    layer_maps = _validate_layers(layers)
    segments = parse_template(template)
    renderer = _Renderer({}, layer_maps)
    text = renderer._render(segments, "<template>", 0)
    if renderer.missing:
        raise EnvMissingKeyError(renderer.missing)
    return text
