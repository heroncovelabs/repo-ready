"""Layered environment variable template resolution (variant d28f-176).

Templates may reference variables with ``${NAME}`` or ``${NAME:-default}``.
The ``:-`` form follows POSIX shell semantics: the default is used when the
variable is unset *or empty*.  Defaults may themselves contain references.  A
``$`` that is not followed by ``{`` is literal text.

Variables come from an ordered sequence of layers.  Layers are applied from
lowest to highest precedence, so a later layer overrides an earlier one.  A
variable value may itself be a template, which is expanded recursively.
Reference cycles raise :class:`EnvCycleError` and unresolvable references
raise :class:`EnvMissingKeyError`; both are subclasses of
:class:`EnvResolveError`, which subclasses ``ValueError``.

Only the standard library is used, and output ordering is deterministic
(variable names are always processed and returned in sorted order).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "MAX_NESTING",
    "MAX_REFERENCE_DEPTH",
    "EnvCycleError",
    "EnvMissingKeyError",
    "EnvResolveError",
    "EnvTemplateError",
    "Literal",
    "Reference",
    "Segment",
    "find_missing_keys",
    "merge_layers",
    "parse_template",
    "resolve_env",
    "resolve_template",
]

MAX_NESTING = 32
"""Maximum nesting depth of ``${...:-...}`` defaults inside one template."""

MAX_REFERENCE_DEPTH = 64
"""Maximum length of a chain of variables expanding into each other."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for every error raised by this module."""


class EnvTemplateError(EnvResolveError):
    """A template is malformed (bad syntax, bad name, nesting too deep)."""


class EnvCycleError(EnvResolveError):
    """Variables reference each other in a loop.

    ``cycle`` lists the names along the loop; the first and last entries are equal.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cycle in variable references: " + " -> ".join(cycle))


class EnvMissingKeyError(EnvResolveError):
    """A referenced variable is unset and has no default.

    ``key`` is the missing name.  ``path`` lists the variables whose expansion
    led to the reference, outermost first (empty for a top-level template).
    """

    def __init__(self, key: str, path: tuple[str, ...]) -> None:
        self.key = key
        self.path = path
        message = f"missing variable {key!r}"
        if path:
            message += " (referenced via " + " -> ".join(path) + ")"
        super().__init__(message)


@dataclass(frozen=True)
class Literal:
    """Plain text copied verbatim into the output."""

    text: str


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when no default was written, otherwise the parsed
    segments of the default (possibly empty).
    """

    name: str
    default: tuple[Segment, ...] | None = None


Segment = Union[Literal, Reference]


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _check_name(name: object, what: str = "variable name") -> str:
    if type(name) is not str:
        raise TypeError(f"{what} must be a str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvTemplateError(f"invalid {what}: {name!r}")
    return name


def _check_value(value: object, key: str) -> str:
    if type(value) is not str:
        raise TypeError(f"value for {key!r} must be a str, not {type(value).__name__}")
    if "\x00" in value:
        raise EnvResolveError(f"value for {key!r} contains a NUL character")
    return value


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------


def parse_template(template: str) -> tuple[Segment, ...]:
    """Parse ``template`` into literal and reference segments.

    Raises :class:`TypeError` for a non-``str`` argument and
    :class:`EnvTemplateError` for malformed syntax.
    """
    if type(template) is not str:
        raise TypeError(f"template must be a str, not {type(template).__name__}")
    segments, pos = _parse_segments(template, 0, in_default=False, depth=0)
    if pos != len(template):  # pragma: no cover - defensive; top level stops only at end
        raise EnvTemplateError(f"unexpected text at position {pos}")
    return segments


def _parse_segments(
    text: str, pos: int, *, in_default: bool, depth: int
) -> tuple[tuple[Segment, ...], int]:
    segments: list[Segment] = []
    buffer: list[str] = []
    length = len(text)

    def flush() -> None:
        if buffer:
            segments.append(Literal("".join(buffer)))
            buffer.clear()

    while pos < length:
        char = text[pos]
        if char == "$" and text.startswith("{", pos + 1):
            flush()
            reference, pos = _parse_reference(text, pos + 2, depth)
            segments.append(reference)
        elif char == "}" and in_default:
            break
        else:
            buffer.append(char)
            pos += 1
    flush()
    if in_default and pos >= length:
        raise EnvTemplateError("unterminated default value: missing '}'")
    return tuple(segments), pos


def _parse_reference(text: str, pos: int, depth: int) -> tuple[Reference, int]:
    """Parse a reference whose ``${`` has been consumed; ``pos`` follows it."""
    if depth + 1 > MAX_NESTING:
        raise EnvTemplateError(f"references nested deeper than {MAX_NESTING} levels")
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise EnvTemplateError(f"invalid variable name at position {pos}")
    name = match.group(0)
    pos = match.end()
    if text.startswith(":-", pos):
        default, pos = _parse_segments(text, pos + 2, in_default=True, depth=depth + 1)
        # _parse_segments stopped on the closing '}'.
        return Reference(name, default), pos + 1
    if text.startswith("}", pos):
        return Reference(name, None), pos + 1
    if pos >= len(text):
        raise EnvTemplateError(f"unterminated reference to {name!r}: missing '}}'")
    raise EnvTemplateError(f"unsupported syntax after {name!r} at position {pos}")


# ---------------------------------------------------------------------------
# layers
# ---------------------------------------------------------------------------


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Validate ``layers`` and merge them; later layers win.

    Every layer must be a mapping with ``str`` keys that are valid variable
    names and ``str`` values.  The result is a new dict in sorted key order.
    """
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, not {type(layers).__name__}")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            _check_name(key, "variable name")
            merged[key] = _check_value(value, key)
    return {key: merged[key] for key in sorted(merged)}


def _check_names(names: Sequence[str] | None) -> tuple[str, ...] | None:
    if names is None:
        return None
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        raise TypeError(f"names must be a sequence of str or None, not {type(names).__name__}")
    checked = [_check_name(name) for name in names]
    return tuple(sorted(set(checked)))


# ---------------------------------------------------------------------------
# resolution
# ---------------------------------------------------------------------------


class _Resolver:
    def __init__(self, table: Mapping[str, str], missing: set[str] | None = None) -> None:
        self._table = table
        # When ``missing`` is a set, unset references are recorded there and
        # expand to "" instead of raising.
        self._missing = missing
        self._parsed: dict[str, tuple[Segment, ...]] = {}
        self._memo: dict[str, str] = {}

    def value_of(self, name: str, stack: tuple[str, ...]) -> str:
        if name in self._memo:
            return self._memo[name]
        if name in stack:
            loop = stack[stack.index(name):] + (name,)
            raise EnvCycleError(loop)
        if len(stack) >= MAX_REFERENCE_DEPTH:
            raise EnvResolveError(
                f"reference chain longer than {MAX_REFERENCE_DEPTH}: " + " -> ".join(stack)
            )
        if name not in self._parsed:
            self._parsed[name] = parse_template(self._table[name])
        result = self.expand(self._parsed[name], stack + (name,))
        self._memo[name] = result
        return result

    def expand(self, segments: tuple[Segment, ...], stack: tuple[str, ...]) -> str:
        parts: list[str] = []
        for segment in segments:
            if isinstance(segment, Literal):
                parts.append(segment.text)
                continue
            if segment.name in self._table:
                value = self.value_of(segment.name, stack)
                if value == "" and segment.default is not None:
                    parts.append(self.expand(segment.default, stack))
                else:
                    parts.append(value)
            elif segment.default is not None:
                parts.append(self.expand(segment.default, stack))
            elif self._missing is not None:
                self._missing.add(segment.name)
            else:
                raise EnvMissingKeyError(segment.name, stack)
        return "".join(parts)


def resolve_template(template: str, layers: Sequence[Mapping[str, str]]) -> str:
    """Expand ``template`` using the variables from ``layers``."""
    segments = parse_template(template)
    table = merge_layers(layers)
    return _Resolver(table).expand(segments, ())


def resolve_env(
    layers: Sequence[Mapping[str, str]], names: Sequence[str] | None = None
) -> dict[str, str]:
    """Resolve variables from ``layers`` into a new dict sorted by name.

    With ``names`` of ``None`` every variable defined in any layer is resolved.
    Otherwise only the given names are resolved (duplicates are ignored).  A
    requested name that no layer defines raises :class:`EnvMissingKeyError`.
    """
    table = merge_layers(layers)
    targets = _check_names(names)
    if targets is None:
        targets = tuple(sorted(table))
    resolver = _Resolver(table)
    result: dict[str, str] = {}
    for name in targets:
        if name not in table:
            raise EnvMissingKeyError(name, ())
        result[name] = resolver.value_of(name, ())
    return result


def find_missing_keys(
    layers: Sequence[Mapping[str, str]], names: Sequence[str] | None = None
) -> tuple[str, ...]:
    """Return the sorted names that resolution would find missing, without raising.

    Expands the variables selected by ``names`` (all variables when ``None``)
    exactly as :func:`resolve_env` does, but records each unset reference that
    has no default instead of raising on it.  Cycles still raise
    :class:`EnvCycleError`.
    """
    table = merge_layers(layers)
    targets = _check_names(names)
    if targets is None:
        targets = tuple(sorted(table))
    missing: set[str] = set()
    resolver = _Resolver(table, missing)
    for name in targets:
        if name not in table:
            missing.add(name)
        else:
            resolver.value_of(name, ())
    return tuple(sorted(missing))
