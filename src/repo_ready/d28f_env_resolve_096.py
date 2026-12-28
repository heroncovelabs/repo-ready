"""Resolve layered environment variable templates such as ``${VAR:-default}``.

A *template* is a mapping of key names to strings that may reference other
variables with ``${NAME}`` (required) or ``${NAME:-default}`` (with a fallback).
A reference is resolved in this order:

1. another template key (its own resolved value, resolved recursively);
2. the *layers* passed to :func:`resolve_env`, highest priority first (the last
   layer wins), whose values are used literally and never expanded;
3. the reference's ``:-default`` text, which is literal;
4. otherwise the reference is missing and resolution fails.

Defaults cannot contain ``{``, ``}`` or nested references, and ``$`` not
followed by ``{`` is literal.  Cycles between template keys are detected and
reported with the full path.  Everything is pure stdlib, deterministic, and
ordered by key name; all inputs are validated before any resolution happens.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "CircularReferenceError",
    "EnvResolveError",
    "MissingKey",
    "MissingVariableError",
    "Reference",
    "TemplateSyntaxError",
    "find_missing_keys",
    "parse_template",
    "resolve_env",
]

_NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
_NAME_RE = re.compile(rf"{_NAME_PATTERN}\Z")
_REF_RE = re.compile(rf"\$\{{({_NAME_PATTERN})(?::-([^{{}}]*))?\}}")


class EnvResolveError(ValueError):
    """Base class for every error raised by this module."""


class TemplateSyntaxError(EnvResolveError):
    """A template contains a ``${`` that is not a valid reference.

    ``key`` is the template key and ``offset`` the character index of the bad
    ``${``.  The template text itself is never included in the message.
    """

    def __init__(self, key: str, offset: int) -> None:
        self.key = key
        self.offset = offset
        super().__init__(f"invalid reference in template {key!r} at offset {offset}")


class MissingVariableError(EnvResolveError):
    """One or more references have no value, no default and no template key.

    ``missing`` holds every unresolved :class:`MissingKey`, sorted.
    """

    def __init__(self, missing: tuple[MissingKey, ...]) -> None:
        self.missing = missing
        described = ", ".join(
            f"{item.name} (referenced by {item.referenced_by})" for item in missing
        )
        super().__init__(f"missing environment variables: {described}")


class CircularReferenceError(EnvResolveError):
    """Template keys reference each other in a cycle.

    ``cycle`` is the path of keys, starting and ending with the same key.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("circular reference: " + " -> ".join(cycle))


@dataclass(frozen=True)
class Reference:
    """A ``${NAME}`` or ``${NAME:-default}`` reference; ``default`` is ``None`` when absent."""

    name: str
    default: str | None = None


@dataclass(frozen=True)
class MissingKey:
    """An unresolvable reference to ``name`` found inside template ``referenced_by``."""

    name: str
    referenced_by: str


Segment = str | Reference


def _check_name(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    if _NAME_RE.match(value) is None:
        raise EnvResolveError(f"{what} {value!r} is not a valid variable name")
    return value


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    return value


def parse_template(key: str, text: str) -> tuple[Segment, ...]:
    """Split ``text`` into literal ``str`` segments and :class:`Reference` objects.

    Raises :class:`TemplateSyntaxError` when a ``${`` does not start a valid
    reference, and :class:`TypeError` when ``key`` or ``text`` is not a ``str``.
    """
    _check_text(key, "template key")
    _check_text(text, "template value")
    segments: list[Segment] = []
    literal_start = 0
    position = 0
    while True:
        index = text.find("${", position)
        if index < 0:
            break
        match = _REF_RE.match(text, index)
        if match is None:
            raise TemplateSyntaxError(key, index)
        if index > literal_start:
            segments.append(text[literal_start:index])
        segments.append(Reference(match.group(1), match.group(2)))
        position = literal_start = match.end()
    if literal_start < len(text):
        segments.append(text[literal_start:])
    return tuple(segments)


def _validate_inputs(
    templates: Mapping[str, str], layers: Sequence[Mapping[str, str]]
) -> tuple[dict[str, tuple[Segment, ...]], tuple[dict[str, str], ...]]:
    if not isinstance(templates, Mapping):
        raise TypeError(f"templates must be a Mapping, not {type(templates).__name__}")
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a Sequence of Mappings, not {type(layers).__name__}")

    parsed: dict[str, tuple[Segment, ...]] = {}
    for key in templates:
        _check_name(key, "template key")
        parsed[key] = parse_template(key, templates[key])

    checked_layers: list[dict[str, str]] = []
    for position, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layers[{position}] must be a Mapping, not {type(layer).__name__}")
        copied: dict[str, str] = {}
        for name in layer:
            _check_name(name, f"layers[{position}] key")
            copied[name] = _check_text(layer[name], f"layers[{position}][{name!r}] value")
        checked_layers.append(copied)

    return dict(sorted(parsed.items())), tuple(checked_layers)


def _layer_lookup(name: str, layers: tuple[dict[str, str], ...]) -> str | None:
    for layer in reversed(layers):
        if name in layer:
            return layer[name]
    return None


def find_missing_keys(
    templates: Mapping[str, str], layers: Sequence[Mapping[str, str]] = ()
) -> tuple[MissingKey, ...]:
    """Return every reference that cannot be resolved, sorted and de-duplicated.

    A reference is unresolved when its name is neither a template key, nor set
    in a layer, nor given a ``:-default``.  Cycles are not checked here.
    """
    parsed, checked_layers = _validate_inputs(templates, layers)
    missing: set[MissingKey] = set()
    for key, segments in parsed.items():
        for segment in segments:
            if not isinstance(segment, Reference) or segment.default is not None:
                continue
            if segment.name in parsed or _layer_lookup(segment.name, checked_layers) is not None:
                continue
            missing.add(MissingKey(segment.name, key))
    return tuple(sorted(missing, key=lambda item: (item.name, item.referenced_by)))


def _render(
    segments: tuple[Segment, ...],
    resolved: dict[str, str],
    checked_layers: tuple[dict[str, str], ...],
) -> str:
    parts: list[str] = []
    for segment in segments:
        if isinstance(segment, str):
            parts.append(segment)
            continue
        if segment.name in resolved:
            parts.append(resolved[segment.name])
            continue
        value = _layer_lookup(segment.name, checked_layers)
        if value is None:
            value = segment.default
        if value is None:  # pragma: no cover - guarded by find_missing_keys
            raise MissingVariableError((MissingKey(segment.name, "?"),))
        parts.append(value)
    return "".join(parts)


def resolve_env(
    templates: Mapping[str, str], layers: Sequence[Mapping[str, str]] = ()
) -> dict[str, str]:
    """Resolve every template and return ``{key: value}`` sorted by key.

    ``templates`` maps names to template strings.  ``layers`` are fallback
    environments ordered from lowest to highest priority; they supply values
    for references that are not template keys.  Inputs are validated fully,
    including entries that would not affect the result.

    Raises :class:`TypeError` for wrong argument types,
    :class:`EnvResolveError` for invalid names, :class:`TemplateSyntaxError`
    for malformed references, :class:`MissingVariableError` for unresolvable
    references and :class:`CircularReferenceError` for cycles.
    """
    parsed, checked_layers = _validate_inputs(templates, layers)
    missing = find_missing_keys(templates, layers)
    if missing:
        raise MissingVariableError(missing)

    def refs_of(key: str) -> list[Reference]:
        return [segment for segment in parsed[key] if isinstance(segment, Reference)]

    resolved: dict[str, str] = {}
    for root in parsed:
        if root in resolved:
            continue
        path = [root]
        on_path = {root}
        pending = [iter(refs_of(root))]
        while path:
            reference = next(pending[-1], None)
            if reference is None:
                key = path.pop()
                pending.pop()
                on_path.discard(key)
                resolved[key] = _render(parsed[key], resolved, checked_layers)
                continue
            name = reference.name
            if name not in parsed or name in resolved:
                continue
            if name in on_path:
                cycle = path[path.index(name):] + [name]
                raise CircularReferenceError(tuple(cycle))
            path.append(name)
            on_path.add(name)
            pending.append(iter(refs_of(name)))

    return {key: resolved[key] for key in parsed}
