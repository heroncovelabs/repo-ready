"""Layered environment variable template resolution (variant d30b-006).

Templates use the shell-like forms ``${NAME}`` and ``${NAME:-default}``.  A
``:-`` default is used when the name is undefined *or* resolves to the empty
string.  Defaults may themselves contain references.  A bare ``$`` that is not
followed by ``{`` is literal text.

Variables come from *layers*: a sequence of mappings where earlier layers take
precedence over later ones.  Values in any layer may reference other
variables, which are looked up across all layers.

The module is pure standard library and never touches ``os.environ``.

Errors (all subclass :class:`EnvResolveError`, a :class:`ValueError`):

- :class:`EnvTemplateError` - malformed template or invalid variable name;
- :class:`MissingKeyError` - referenced name is undefined and has no default;
  ``key`` is the missing name and ``chain`` the names being resolved that led
  to it;
- :class:`CycleError` - a name references itself, directly or indirectly;
  ``cycle`` lists the names forming the loop.

Wrong argument types raise :class:`TypeError`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "MAX_CHAIN_DEPTH",
    "MAX_NESTING_DEPTH",
    "CycleError",
    "EnvResolveError",
    "EnvTemplateError",
    "Literal",
    "MissingKeyError",
    "Part",
    "Reference",
    "parse_template",
    "resolve_layers",
    "resolve_template",
    "validate_name",
]

MAX_CHAIN_DEPTH = 256
"""Maximum number of variables resolved along one reference chain."""

MAX_NESTING_DEPTH = 64
"""Maximum ``${...}`` nesting depth accepted inside one template."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for all resolution failures."""


class EnvTemplateError(EnvResolveError):
    """A template or variable name is malformed."""


class MissingKeyError(EnvResolveError):
    """A referenced variable is undefined and has no default."""

    def __init__(self, key: str, chain: tuple[str, ...]) -> None:
        self.key = key
        self.chain = chain
        if chain:
            message = f"missing key {key!r} (referenced from {' -> '.join(chain)})"
        else:
            message = f"missing key {key!r}"
        super().__init__(message)


class CycleError(EnvResolveError):
    """A variable reference cycle was found."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("reference cycle: " + " -> ".join(cycle))


@dataclass(frozen=True)
class Literal:
    """Literal text inside a parsed template."""

    text: str


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when no ``:-`` clause was given; otherwise it is the
    parsed default, which may be empty.
    """

    name: str
    default: tuple[Part, ...] | None


Part = Literal | Reference


def validate_name(name: object) -> str:
    """Return ``name`` if it is a valid variable name, else raise."""
    if not isinstance(name, str):
        raise TypeError(f"variable name must be str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvTemplateError(f"invalid variable name {name!r}")
    return name


def parse_template(template: object) -> tuple[Part, ...]:
    """Parse ``template`` into literal and reference parts."""
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    parts, pos = _parse(template, 0, in_default=False, depth=0)
    if pos != len(template):  # pragma: no cover - defensive; parser consumes all
        raise EnvTemplateError(f"unexpected text at offset {pos}")
    return parts


def _parse(text: str, pos: int, in_default: bool, depth: int) -> tuple[tuple[Part, ...], int]:
    parts: list[Part] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            parts.append(Literal("".join(buf)))
            buf.clear()

    while pos < len(text):
        char = text[pos]
        if char == "}" and in_default:
            break
        if char == "$" and text.startswith("${", pos):
            flush()
            ref, pos = _parse_reference(text, pos + 2, depth + 1)
            parts.append(ref)
            continue
        buf.append(char)
        pos += 1
    flush()
    if in_default and pos >= len(text):
        raise EnvTemplateError("unterminated default: missing '}'")
    return tuple(parts), pos


def _parse_reference(text: str, pos: int, depth: int) -> tuple[Reference, int]:
    if depth > MAX_NESTING_DEPTH:
        raise EnvTemplateError(f"template nesting deeper than {MAX_NESTING_DEPTH}")
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise EnvTemplateError(f"invalid variable name at offset {pos}")
    name = match.group(0)
    pos = match.end()
    if text.startswith("}", pos):
        return Reference(name, None), pos + 1
    if text.startswith(":-", pos):
        default, pos = _parse(text, pos + 2, in_default=True, depth=depth)
        # _parse stops only at '}' when in_default, so it is safe to consume it.
        return Reference(name, default), pos + 1
    if pos >= len(text):
        raise EnvTemplateError(f"unterminated reference {name!r}: missing '}}'")
    raise EnvTemplateError(f"invalid reference {name!r} at offset {pos}")


def _check_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if not isinstance(layers, (list, tuple)):
        raise TypeError(f"layers must be a list or tuple, not {type(layers).__name__}")
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            validate_name(key)
            if not isinstance(value, str):
                raise TypeError(
                    f"value for {key!r} in layer {index} must be str, not {type(value).__name__}"
                )
        checked.append(layer)
    return tuple(checked)


class _Resolver:
    def __init__(self, layers: tuple[Mapping[str, str], ...]) -> None:
        self._layers = layers
        self._cache: dict[str, str] = {}
        self._parsed: dict[str, tuple[Part, ...]] = {}

    def _lookup(self, name: str) -> str | None:
        for layer in self._layers:
            if name in layer:
                return layer[name]
        return None

    def name_value(self, name: str, stack: tuple[str, ...]) -> str | None:
        """Resolve ``name``; return None when it is undefined in every layer."""
        if name in stack:
            start = stack.index(name)
            raise CycleError(stack[start:] + (name,))
        if name in self._cache:
            return self._cache[name]
        raw = self._lookup(name)
        if raw is None:
            return None
        if len(stack) >= MAX_CHAIN_DEPTH:
            raise EnvResolveError(f"reference chain deeper than {MAX_CHAIN_DEPTH}")
        parts = self._parsed.get(name)
        if parts is None:
            try:
                parts = parse_template(raw)
            except EnvTemplateError as exc:
                raise EnvTemplateError(f"in value of {name!r}: {exc}") from None
            self._parsed[name] = parts
        value = self.expand(parts, stack + (name,))
        self._cache[name] = value
        return value

    def expand(self, parts: tuple[Part, ...], stack: tuple[str, ...]) -> str:
        out: list[str] = []
        for part in parts:
            if isinstance(part, Literal):
                out.append(part.text)
                continue
            value = self.name_value(part.name, stack)
            if value is None or value == "":
                if part.default is not None:
                    value = self.expand(part.default, stack)
                elif value is None:
                    raise MissingKeyError(part.name, stack)
            out.append(value)
        return "".join(out)


def resolve_template(template: str, layers: Sequence[Mapping[str, str]]) -> str:
    """Expand one ``template`` against ``layers`` (earlier layers win)."""
    parts = parse_template(template)
    resolver = _Resolver(_check_layers(layers))
    return resolver.expand(parts, ())


def resolve_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Resolve every variable defined in ``layers``.

    Returns a dict whose keys are sorted, so output and the first error raised
    are deterministic.  Each key takes its value from the first layer defining it.
    """
    checked = _check_layers(layers)
    resolver = _Resolver(checked)
    names: set[str] = set()
    for layer in checked:
        names.update(layer.keys())
    result: dict[str, str] = {}
    for name in sorted(names):
        value = resolver.name_value(name, ())
        if value is None:  # pragma: no cover - name came from a layer
            raise MissingKeyError(name, ())
        result[name] = value
    return result
