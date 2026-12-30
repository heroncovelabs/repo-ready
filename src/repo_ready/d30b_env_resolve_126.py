"""Resolve layered environment variable templates.

Templates use the shell-style forms ``${NAME}`` and ``${NAME:-default}``.
``default`` may itself contain references, which are expanded only when it is
needed. A reference is satisfied by the variable's value when that value is
set and non-empty; otherwise its default is used if one was given.

Layers are sequences of mappings from variable name to raw template text.
Later layers override earlier ones, and a name is resolved through the
highest-precedence layer that defines it.

- ``resolve_template(template, layers)`` expands one template.
- ``resolve_env(layers)`` expands every defined name, sorted by name.
- ``find_references(template)`` lists the references in a template, in order
  of appearance, including references nested inside defaults.

Problems raise subclasses of ``EnvResolveError`` (a ``ValueError``):
``EnvMissingKeyError`` for references with no value and no default,
``EnvCycleError`` for variables that reference themselves, and plain
``EnvResolveError`` for malformed templates or names. Wrong argument types
raise ``TypeError``. Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "EnvCycleError",
    "EnvMissingKeyError",
    "EnvResolution",
    "EnvResolveError",
    "Reference",
    "find_references",
    "resolve_env",
    "resolve_template",
]

MAX_DEPTH = 100

_NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
_NAME_RE = re.compile(_NAME_PATTERN)
_NAME_PREFIX_RE = re.compile(_NAME_PATTERN)
_OPEN = "${"
_DEFAULT_SEP = ":-"


class EnvResolveError(ValueError):
    """Base error for malformed templates, names, or layers."""


class EnvMissingKeyError(EnvResolveError):
    """One or more references have no value and no default."""

    def __init__(self, missing: tuple[str, ...]) -> None:
        self.missing = missing
        super().__init__("missing environment keys with no default: " + ", ".join(missing))


class EnvCycleError(EnvResolveError):
    """A variable depends on itself. ``cycle`` lists the loop, first name repeated last."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cycle detected: " + " -> ".join(cycle))


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` occurrence.

    ``default`` is the raw, unexpanded default text, or ``None`` when no
    default was given (``${name}``). ``${name:-}`` has the default ``""``.
    """

    name: str
    default: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("Reference.name must be a str")
        if _NAME_RE.fullmatch(self.name) is None:
            raise EnvResolveError(f"invalid variable name: {self.name!r}")
        if self.default is not None and not isinstance(self.default, str):
            raise TypeError("Reference.default must be a str or None")


@dataclass(frozen=True)
class EnvResolution:
    """Fully expanded variables, sorted by name."""

    values: tuple[tuple[str, str], ...]

    def as_dict(self) -> dict[str, str]:
        return dict(self.values)


# A parsed template is a sequence of literal strings and Reference objects.
_Part = str | Reference


def _parse(text: str) -> tuple[_Part, ...]:
    """Split a template into literal text and references, validating syntax."""
    parts: list[_Part] = []
    pos = 0
    n = len(text)
    while pos < n:
        start = text.find(_OPEN, pos)
        if start == -1:
            parts.append(text[pos:])
            break
        if start > pos:
            parts.append(text[pos:start])
        name_match = _NAME_PREFIX_RE.match(text, start + 2)
        if name_match is None:
            raise EnvResolveError(f"invalid reference at offset {start}")
        name = name_match.group()
        after = name_match.end()
        if text.startswith("}", after):
            parts.append(Reference(name))
            pos = after + 1
        elif text.startswith(_DEFAULT_SEP, after):
            default_start = after + len(_DEFAULT_SEP)
            end = _find_closing_brace(text, default_start, start)
            default = text[default_start:end]
            _parse(default)  # validate nested references eagerly
            parts.append(Reference(name, default))
            pos = end + 1
        else:
            raise EnvResolveError(f"invalid reference at offset {start}")
    return tuple(parts)


def _find_closing_brace(text: str, pos: int, start: int) -> int:
    """Return the index of the ``}`` closing a default that begins at ``pos``."""
    depth = 0
    n = len(text)
    while pos < n:
        if text.startswith(_OPEN, pos):
            depth += 1
            pos += 2
            continue
        if text[pos] == "}":
            if depth == 0:
                return pos
            depth -= 1
        pos += 1
    raise EnvResolveError(f"unterminated reference at offset {start}")


def find_references(template: str) -> tuple[Reference, ...]:
    """Return every reference in ``template`` in order, including nested ones."""
    if not isinstance(template, str):
        raise TypeError("template must be a str")
    found: list[Reference] = []
    _collect(_parse(template), found)
    return tuple(found)


def _collect(parts: tuple[_Part, ...], found: list[Reference]) -> None:
    for part in parts:
        if isinstance(part, Reference):
            found.append(part)
            if part.default is not None:
                _collect(_parse(part.default), found)


# Sentinel for a lookup or expansion that failed because of missing keys.
_FAILED = object()


def _check_layers(layers: object) -> list[dict[str, str]]:
    """Validate ``layers`` and return them as plain dicts, later layers last."""
    if not isinstance(layers, (list, tuple)):
        raise TypeError("layers must be a list or tuple of mappings")
    checked: list[dict[str, str]] = []
    for layer in layers:
        if not isinstance(layer, Mapping):
            raise TypeError("each layer must be a mapping")
        table: dict[str, str] = {}
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError("variable names must be str")
            if _NAME_RE.fullmatch(key) is None:
                raise EnvResolveError(f"invalid variable name: {key!r}")
            if not isinstance(value, str):
                raise TypeError(f"value for {key} must be a str")
            table[key] = value
        checked.append(table)
    return checked


class _Resolver:
    def __init__(self, layers: object) -> None:
        self._raw: dict[str, str] = {}
        for table in _check_layers(layers):
            self._raw.update(table)
        self._memo: dict[str, str] = {}
        self._missing: set[str] = set()

    def value_of(self, name: str, stack: tuple[str, ...]) -> str | None | object:
        """Return the expanded value, ``None`` if unset, or ``_FAILED``."""
        if name in stack:
            loop = stack[stack.index(name):] + (name,)
            raise EnvCycleError(loop)
        if name in self._memo:
            return self._memo[name]
        raw = self._raw.get(name)
        if raw is None:
            return None
        if len(stack) >= MAX_DEPTH:
            raise EnvResolveError(f"reference chain deeper than {MAX_DEPTH} at {name}")
        result = self.expand(_parse(raw), stack + (name,))
        if result is not _FAILED:
            self._memo[name] = result  # type: ignore[assignment]
        return result

    def expand(self, parts: tuple[_Part, ...], stack: tuple[str, ...]) -> str | object:
        out: list[str] = []
        failed = False
        for part in parts:
            if isinstance(part, str):
                out.append(part)
                continue
            value = self.value_of(part.name, stack)
            if value is _FAILED:
                failed = True
                continue
            if value is None or value == "":
                if part.default is not None:
                    fallback = self.expand(_parse(part.default), stack)
                    if fallback is _FAILED:
                        failed = True
                    else:
                        out.append(fallback)  # type: ignore[arg-type]
                    continue
                if value is None:
                    self._missing.add(part.name)
                    failed = True
                    continue
            out.append(value)  # type: ignore[arg-type]
        return _FAILED if failed else "".join(out)

    def raise_if_missing(self) -> None:
        if self._missing:
            raise EnvMissingKeyError(tuple(sorted(self._missing)))


def resolve_template(template: str, layers: Sequence[Mapping[str, str]]) -> str:
    """Expand ``template`` using ``layers`` (later layers override earlier ones)."""
    if not isinstance(template, str):
        raise TypeError("template must be a str")
    resolver = _Resolver(layers)
    result = resolver.expand(_parse(template), ())
    resolver.raise_if_missing()
    if result is _FAILED:  # pragma: no cover - failures always record a missing key
        raise EnvResolveError("template could not be resolved")
    return result  # type: ignore[return-value]


def resolve_env(layers: Sequence[Mapping[str, str]]) -> EnvResolution:
    """Expand every variable defined in ``layers``, sorted by name."""
    resolver = _Resolver(layers)
    names = sorted(resolver._raw)
    for name in names:
        resolver.value_of(name, ())
    resolver.raise_if_missing()
    values = tuple((name, resolver._memo[name]) for name in names)
    return EnvResolution(values)
