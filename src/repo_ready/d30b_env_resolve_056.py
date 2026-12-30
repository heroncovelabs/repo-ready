"""Resolve layered environment variable templates such as ``${VAR:-default}``.

Environment layers are ordered from lowest to highest precedence: a key in a
later layer overrides the same key in an earlier layer.  A layer value is a
template, so it may reference other keys:

- ``${NAME}`` expands to the value of ``NAME``; a missing ``NAME`` is an error.
- ``${NAME:-default}`` expands to the value of ``NAME``, or to ``default`` when
  ``NAME`` is missing or empty (shell semantics).  ``default`` is itself a
  template and may nest further references.
- Any other ``$`` is literal text.  ``}`` outside a reference is literal text.

Every failure raises a typed error that derives from :class:`EnvResolveError`
(itself a :class:`ValueError`):

- :class:`MissingKeyError` names the absent key and the reference chain that
  needed it;
- :class:`CycleError` reports the chain of keys that loops back on itself;
- :class:`EnvResolveError` is raised for malformed templates, invalid key names,
  and expansion that is nested too deeply.

Wrong argument types raise :class:`TypeError`.  Only the standard library is
used and all output is deterministic (keys and diagnostics are sorted).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "MAX_DEPTH",
    "CycleError",
    "EnvResolveError",
    "Literal",
    "MissingKeyError",
    "Reference",
    "Template",
    "find_missing_keys",
    "merge_layers",
    "parse_template",
    "resolve",
    "resolve_all",
]

MAX_DEPTH = 32
"""Maximum template nesting depth and maximum reference-chain depth."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_OPEN = "${"
_DEFAULT_SEP = ":-"


class EnvResolveError(ValueError):
    """Base class for every template or layer error raised by this module."""


class MissingKeyError(EnvResolveError):
    """A referenced key has no value and no default.

    ``key`` is the absent name; ``chain`` is the reference path, outermost key
    first, that led to the lookup.
    """

    def __init__(self, key: str, chain: tuple[str, ...]) -> None:
        self.key = key
        self.chain = chain
        path = " -> ".join(chain) if chain else "<top level>"
        super().__init__(f"missing environment key {key!r} (referenced via {path})")


class CycleError(EnvResolveError):
    """A key's expansion refers back to itself.

    ``cycle`` is the loop of keys in order, starting and ending with the
    repeated key, e.g. ``("A", "B", "A")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cyclic environment reference: " + " -> ".join(cycle))


@dataclass(frozen=True)
class Literal:
    """Plain text inside a template."""

    text: str


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when the reference has no fallback.
    """

    name: str
    default: Template | None = None


Part = Union[Literal, Reference]


@dataclass(frozen=True)
class Template:
    """A parsed template: an ordered tuple of literals and references."""

    parts: tuple[Part, ...]


def _check_name(name: object, what: str = "key") -> str:
    if not isinstance(name, str):
        raise TypeError(f"{what} must be str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvResolveError(f"invalid environment {what} name: {name!r}")
    return name


def _check_text(text: object, what: str) -> str:
    if not isinstance(text, str):
        raise TypeError(f"{what} must be str, not {type(text).__name__}")
    return text


def _check_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, not {type(layers).__name__}")
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            _check_name(key)
            if not isinstance(value, str):
                raise TypeError(f"value for {key!r} in layer {index} must be str, not {type(value).__name__}")
        checked.append(layer)
    return tuple(checked)


def merge_layers(layers: object) -> dict[str, str]:
    """Merge layers into one mapping; later layers override earlier ones."""
    merged: dict[str, str] = {}
    for layer in _check_layers(layers):
        merged.update(layer)
    return merged


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0

    def fail(self, message: str) -> EnvResolveError:
        return EnvResolveError(f"{message} at offset {self.pos} in template {self.text!r}")

    def parse_parts(self, depth: int, in_default: bool) -> tuple[Part, ...]:
        if depth > MAX_DEPTH:
            raise self.fail(f"template nested deeper than {MAX_DEPTH}")
        parts: list[Part] = []
        buf: list[str] = []
        text = self.text
        while self.pos < len(text):
            char = text[self.pos]
            if text.startswith(_OPEN, self.pos):
                if buf:
                    parts.append(Literal("".join(buf)))
                    buf = []
                parts.append(self.parse_reference(depth))
            elif in_default and char == "}":
                break
            else:
                buf.append(char)
                self.pos += 1
        if buf:
            parts.append(Literal("".join(buf)))
        return tuple(parts)

    def parse_reference(self, depth: int) -> Reference:
        self.pos += len(_OPEN)
        match = _NAME_RE.match(self.text, self.pos)
        if match is None:
            raise self.fail("expected variable name after '${'")
        name = match.group(0)
        self.pos = match.end()
        default: Template | None = None
        if self.text.startswith(_DEFAULT_SEP, self.pos):
            self.pos += len(_DEFAULT_SEP)
            default = Template(self.parse_parts(depth + 1, in_default=True))
        if not self.text.startswith("}", self.pos):
            raise self.fail(f"unterminated reference to {name!r}")
        self.pos += 1
        return Reference(name, default)


def parse_template(text: object) -> Template:
    """Parse ``text`` into a :class:`Template`.

    Raises :class:`EnvResolveError` for an unterminated reference, a reference
    without a valid name, or nesting deeper than :data:`MAX_DEPTH`.
    """
    source = _check_text(text, "template")
    parser = _Parser(source)
    parts = parser.parse_parts(0, in_default=False)
    if parser.pos != len(source):  # pragma: no cover - parser stops only at end
        raise parser.fail("unexpected character")
    return Template(parts)


def _lookup(merged: Mapping[str, str], name: str, chain: tuple[str, ...]) -> str | None:
    if len(chain) > MAX_DEPTH:
        raise EnvResolveError(f"reference chain deeper than {MAX_DEPTH}: {' -> '.join(chain)}")
    return merged.get(name)


def _render(template: Template, merged: Mapping[str, str], chain: tuple[str, ...]) -> str:
    out: list[str] = []
    for part in template.parts:
        if isinstance(part, Literal):
            out.append(part.text)
            continue
        if part.name in chain:
            start = chain.index(part.name)
            raise CycleError(chain[start:] + (part.name,))
        value = _lookup(merged, part.name, chain)
        next_chain = chain + (part.name,)
        if part.default is not None and not value:
            out.append(_render(part.default, merged, next_chain))
        elif value is None:
            raise MissingKeyError(part.name, chain)
        else:
            out.append(_render(parse_template(value), merged, next_chain))
    return "".join(out)


def resolve(key: object, layers: object) -> str:
    """Return the fully expanded value of ``key`` across ``layers``.

    Raises :class:`MissingKeyError` if ``key`` is absent, :class:`CycleError`
    if its expansion loops, and :class:`EnvResolveError` for malformed values.
    """
    name = _check_name(key)
    merged = merge_layers(layers)
    if name not in merged:
        raise MissingKeyError(name, ())
    return _render(parse_template(merged[name]), merged, (name,))


def resolve_all(layers: object) -> dict[str, str]:
    """Resolve every key in ``layers``; the result is sorted by key."""
    merged = merge_layers(layers)
    return {name: resolve(name, [merged]) for name in sorted(merged)}


def _collect_missing(
    template: Template,
    merged: Mapping[str, str],
    chain: tuple[str, ...],
    found: set[str],
) -> None:
    for part in template.parts:
        if isinstance(part, Literal):
            continue
        if part.name in chain:
            continue
        value = _lookup(merged, part.name, chain)
        next_chain = chain + (part.name,)
        if part.default is not None and not value:
            _collect_missing(part.default, merged, next_chain, found)
        elif value is None:
            found.add(part.name)
        else:
            _collect_missing(parse_template(value), merged, next_chain, found)


def find_missing_keys(template: object, layers: object) -> tuple[str, ...]:
    """Return sorted names that ``template`` needs but no layer or default supplies.

    Values referenced by ``template`` are followed transitively.  Cycles are
    skipped here; use :func:`resolve` to diagnose them.
    """
    source = _check_text(template, "template")
    merged = merge_layers(layers)
    found: set[str] = set()
    _collect_missing(parse_template(source), merged, (), found)
    return tuple(sorted(found))
