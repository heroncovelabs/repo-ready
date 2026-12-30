"""Resolve layered environment variable templates (variant d30b-066).

A template is a string that may contain references of the form

- ``${NAME}``           - the value of ``NAME``; missing ``NAME`` is an error;
- ``${NAME:-default}``  - the value of ``NAME`` when defined, otherwise
  ``default``.  ``default`` is itself a template, so it may reference other
  variables (``${A:-${B:-x}}``).

Anything else, including a ``$`` that is not followed by ``{``, is literal text.

Variables live in *layers*: an ordered sequence of mappings ``name -> template``.
For a lookup, the first layer that defines the name wins (index 0 has the
highest precedence).  Every value found in a layer is itself a template and is
expanded recursively.

Errors (all subclass :class:`EnvResolveError`, itself a :class:`ValueError`):

- :class:`TemplateSyntaxError` - malformed template text (bad name, unterminated
  reference, nesting too deep);
- :class:`MissingVariableError` - a referenced name is undefined and has no
  default; ``path`` lists the names whose expansion led to it;
- :class:`CyclicReferenceError` - a variable (transitively) references itself;
  ``cycle`` is the reference chain, starting and ending with the repeated name.

Wrong argument types raise :class:`TypeError`; malformed names, keys and values
raise :class:`ValueError` (or :class:`TemplateSyntaxError` for bad template text).

The module is stdlib-only and deterministic: :func:`resolve_env` returns entries
sorted by name, and the first error in that order is the one raised.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "CyclicReferenceError",
    "EnvResolveError",
    "MAX_NESTING_DEPTH",
    "MissingVariableError",
    "ResolvedEnv",
    "TemplateSyntaxError",
    "resolve_env",
    "resolve_template",
]

MAX_NESTING_DEPTH = 32

_NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
_NAME_RE = re.compile(_NAME_PATTERN)
_NAME_PREFIX_RE = re.compile(_NAME_PATTERN)


class EnvResolveError(ValueError):
    """Base class for all resolution errors raised by this module."""


class TemplateSyntaxError(EnvResolveError):
    """Template text is malformed; ``position`` is the offset of the problem."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at offset {position}")
        self.position = position


class MissingVariableError(EnvResolveError):
    """A referenced variable is undefined and has no default.

    ``name`` is the missing variable; ``path`` is the tuple of variable names
    being expanded when the reference was made (outermost first).
    """

    def __init__(self, name: str, path: tuple[str, ...]) -> None:
        self.name = name
        self.path = path
        if path:
            message = f"missing variable {name!r} referenced via {' -> '.join(path)}"
        else:
            message = f"missing variable {name!r}"
        super().__init__(message)


class CyclicReferenceError(EnvResolveError):
    """A variable references itself, directly or through other variables.

    ``cycle`` is the reference chain; its first and last items are the same name.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cyclic variable reference: " + " -> ".join(cycle))


@dataclass(frozen=True)
class ResolvedEnv:
    """Fully expanded variables, sorted by name.

    ``values`` is a tuple of ``(name, value)`` pairs with unique, sorted names.
    """

    values: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.values, tuple):
            raise TypeError("ResolvedEnv.values must be a tuple of (name, value) pairs")
        previous: str | None = None
        for item in self.values:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError("ResolvedEnv.values entries must be (name, value) pairs")
            name, value = item
            if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
                raise ValueError(f"invalid variable name in ResolvedEnv: {name!r}")
            if not isinstance(value, str):
                raise TypeError(f"value for {name!r} must be str")
            if previous is not None and name <= previous:
                raise ValueError("ResolvedEnv.values must be sorted by unique name")
            previous = name

    def as_dict(self) -> dict[str, str]:
        """Return the resolved variables as a new ``dict``."""
        return dict(self.values)

    def get(self, name: str) -> str:
        """Return the value of ``name``; raise ``KeyError`` when it was not resolved."""
        for key, value in self.values:
            if key == name:
                return value
        raise KeyError(name)


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Part, ...] | None


_Part = str | _Ref


def _parse_sequence(text: str, pos: int, depth: int, nested: bool) -> tuple[list[_Part], int]:
    """Parse template text from ``pos``.

    When ``nested`` is true, parsing stops before an unescaped closing brace and
    the caller checks for it; otherwise parsing runs to the end of ``text``.
    """
    parts: list[_Part] = []
    literal: list[str] = []
    length = len(text)
    i = pos
    while i < length:
        char = text[i]
        if nested and char == "}":
            break
        if char == "$" and text.startswith("{", i + 1):
            if depth >= MAX_NESTING_DEPTH:
                raise TemplateSyntaxError("reference nesting is too deep", i)
            if literal:
                parts.append("".join(literal))
                literal = []
            name_match = _NAME_PREFIX_RE.match(text, i + 2)
            if name_match is None:
                raise TemplateSyntaxError("expected a variable name after '${'", i)
            name = name_match.group(0)
            j = name_match.end()
            if j >= length:
                raise TemplateSyntaxError(f"unterminated reference to {name!r}", i)
            if text.startswith("}", j):
                parts.append(_Ref(name, None))
                i = j + 1
            elif text.startswith(":-", j):
                default, k = _parse_sequence(text, j + 2, depth + 1, True)
                if k >= length or text[k] != "}":
                    raise TemplateSyntaxError(f"unterminated reference to {name!r}", i)
                parts.append(_Ref(name, tuple(default)))
                i = k + 1
            else:
                raise TemplateSyntaxError(f"expected '}}' or ':-' after {name!r}", j)
        else:
            literal.append(char)
            i += 1
    if literal:
        parts.append("".join(literal))
    return parts, i


def _parse(template: str) -> tuple[_Part, ...]:
    parts, _ = _parse_sequence(template, 0, 0, False)
    return tuple(parts)


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{what} must be str, not {type(name).__name__}")
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"{what} is not a valid variable name: {name!r}")
    return name


def _check_layers(layers: object) -> tuple[dict[str, str], ...]:
    """Validate layers and return private copies, checking every record."""
    if not isinstance(layers, (list, tuple)):
        raise TypeError(
            f"layers must be a list or tuple of mappings, not {type(layers).__name__}"
        )
    copies: list[dict[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
        copy: dict[str, str] = {}
        for key in layer:
            _check_name(key, f"key in layer {index}")
        for key in sorted(layer):
            value = layer[key]
            if not isinstance(value, str):
                raise TypeError(
                    f"value for {key!r} in layer {index} must be str, not {type(value).__name__}"
                )
            _parse(value)  # reject malformed templates up front
            copy[key] = value
        copies.append(copy)
    return tuple(copies)


def _expand(parts: Iterable[_Part], layers: tuple[dict[str, str], ...], path: tuple[str, ...]) -> str:
    out: list[str] = []
    for part in parts:
        if isinstance(part, str):
            out.append(part)
        else:
            out.append(_lookup(part.name, part.default, layers, path))
    return "".join(out)


def _lookup(
    name: str,
    default: tuple[_Part, ...] | None,
    layers: tuple[dict[str, str], ...],
    path: tuple[str, ...],
) -> str:
    if name in path:
        raise CyclicReferenceError((*path[path.index(name):], name))
    for layer in layers:
        if name in layer:
            return _expand(_parse(layer[name]), layers, (*path, name))
    if default is not None:
        return _expand(default, layers, path)
    raise MissingVariableError(name, path)


def resolve_template(template: str, layers: list[Mapping[str, str]] | tuple[Mapping[str, str], ...]) -> str:
    """Expand ``template`` against ``layers`` and return the resulting string.

    Raises :class:`TypeError` for wrong argument types, :class:`ValueError` for
    malformed layer records, and the :class:`EnvResolveError` subclasses for
    template, missing-variable and cyclic-reference problems.
    """
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    checked = _check_layers(layers)
    return _expand(_parse(template), checked, ())


def resolve_env(
    layers: list[Mapping[str, str]] | tuple[Mapping[str, str], ...],
    names: list[str] | tuple[str, ...] | None = None,
) -> ResolvedEnv:
    """Resolve variables from ``layers``.

    ``names`` selects the variables to return.  ``None`` means every name defined
    in any layer.  Each name must be a valid variable name and may appear only
    once.  A requested name not defined in any layer raises
    :class:`MissingVariableError`.  Results are sorted by name.
    """
    checked = _check_layers(layers)
    if names is None:
        selected = sorted({key for layer in checked for key in layer})
    else:
        if not isinstance(names, (list, tuple)):
            raise TypeError(f"names must be a list or tuple of str, not {type(names).__name__}")
        for index, name in enumerate(names):
            _check_name(name, f"names[{index}]")
        selected = sorted(names)
        for left, right in zip(selected, selected[1:]):
            if left == right:
                raise ValueError(f"duplicate variable name requested: {left!r}")
    values = tuple((name, _lookup(name, None, checked, ())) for name in selected)
    return ResolvedEnv(values=values)
