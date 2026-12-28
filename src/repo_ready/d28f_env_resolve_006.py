"""Resolve layered environment variable templates such as ``${VAR:-default}``.

A template is a string in which ``${NAME}`` is replaced by the value of the
environment variable ``NAME`` and ``${NAME:-default}`` falls back to
``default`` when ``NAME`` is unset or empty.  Defaults may themselves contain
references, and so may the values of variables (values are templates too).

Layers are sequences of mappings ordered from lowest to highest precedence:
for a name, the last layer that defines it wins.

Failures are reported with typed exceptions:

- :class:`MalformedTemplateError` for syntax errors in a template,
- :class:`CycleError` when a variable (transitively) refers to itself,
- :class:`MissingKeyError` when a variable is unset and has no default.

Input is validated eagerly: every record of every layer is type-checked (and
key names are checked) even if it cannot affect the result.  Nothing is read
from ``os.environ``; the module only uses the standard library.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "CycleError",
    "EnvResolveError",
    "MalformedTemplateError",
    "MissingKeyError",
    "Reference",
    "Resolution",
    "parse_template",
    "resolve_environment",
    "resolve_template",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_OPEN = "${"
_DEFAULT_SEP = ":-"


class EnvResolveError(ValueError):
    """Base class for every error raised by this module."""


class MalformedTemplateError(EnvResolveError):
    """A template has invalid syntax; ``position`` is the offending index."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


class CycleError(EnvResolveError):
    """A variable refers to itself; ``path`` lists the chain of names."""

    def __init__(self, path: tuple[str, ...]) -> None:
        super().__init__("cyclic environment reference: " + " -> ".join(path))
        self.path = path


class MissingKeyError(EnvResolveError):
    """A variable is unset and has no default; ``path`` is the reference chain."""

    def __init__(self, key: str, path: tuple[str, ...]) -> None:
        chain = " -> ".join(path)
        super().__init__(f"missing environment variable {key!r} (referenced via {chain})")
        self.key = key
        self.path = path


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` occurrence in a template.

    ``default`` is ``None`` when the reference has no ``:-`` part; otherwise it
    is the raw (still unresolved) default text, which may be empty.
    """

    name: str
    default: str | None = None


@dataclass(frozen=True)
class Resolution:
    """Result of :func:`resolve_template`.

    ``references`` lists every referenced name once, in order of first
    appearance during resolution.  ``defaulted`` lists the names whose default
    was used, in the same order.
    """

    value: str
    references: tuple[str, ...]
    defaulted: tuple[str, ...]


def parse_template(template: str) -> tuple[str | Reference, ...]:
    """Split ``template`` into literal ``str`` pieces and :class:`Reference` objects.

    Adjacent literal characters are merged.  Default texts are validated
    recursively, so a malformed nested reference is reported here too.
    """
    _check_str(template, "template")
    parts: list[str | Reference] = []
    literal: list[str] = []
    n = len(template)
    i = 0
    while i < n:
        if not template.startswith(_OPEN, i):
            literal.append(template[i])
            i += 1
            continue
        if literal:
            parts.append("".join(literal))
            literal = []
        match = _NAME_RE.match(template, i + 2)
        if match is None:
            raise MalformedTemplateError("expected a variable name after '${'", i)
        name = match.group(0)
        j = match.end()
        if template.startswith("}", j):
            parts.append(Reference(name))
            i = j + 1
        elif template.startswith(_DEFAULT_SEP, j):
            start = j + len(_DEFAULT_SEP)
            end = _find_closing_brace(template, start, i)
            default = template[start:end]
            parse_template(default)  # validate nested syntax eagerly
            parts.append(Reference(name, default))
            i = end + 1
        else:
            raise MalformedTemplateError(f"expected '}}' or ':-' after variable {name!r}", j)
    if literal:
        parts.append("".join(literal))
    return tuple(parts)


def _find_closing_brace(template: str, start: int, open_pos: int) -> int:
    """Return the index of the ``}`` closing the reference opened at ``open_pos``."""
    depth = 0
    k = start
    n = len(template)
    while k < n:
        if template.startswith(_OPEN, k):
            depth += 1
            k += 2
        elif template[k] == "}":
            if depth == 0:
                return k
            depth -= 1
            k += 1
        else:
            k += 1
    raise MalformedTemplateError("unterminated '${' reference", open_pos)


def resolve_template(template: str, layers: Sequence[Mapping[str, str]] = ()) -> Resolution:
    """Resolve ``template`` against ``layers`` (lowest precedence first).

    Raises :class:`TypeError` for wrongly typed arguments, :class:`ValueError`
    for invalid variable names in the layers, and the :class:`EnvResolveError`
    subclasses for template, cycle and missing-key failures.
    """
    _check_str(template, "template")
    _check_layers(layers)
    references: list[str] = []
    defaulted: list[str] = []
    value = _resolve(template, layers, (), references, defaulted)
    return Resolution(value, tuple(references), tuple(defaulted))


def resolve_environment(layers: Sequence[Mapping[str, str]] = ()) -> dict[str, str]:
    """Resolve every variable visible in ``layers``.

    Returns a new dict whose keys are sorted by name.  Each value is the
    highest-precedence definition of that name, resolved as a template.
    """
    _check_layers(layers)
    names: set[str] = set()
    for layer in layers:
        names.update(layer)
    resolved: dict[str, str] = {}
    for name in sorted(names):
        raw = _lookup(layers, name)
        assert raw is not None  # name came from a layer
        resolved[name] = _resolve(raw, layers, (name,), [], [])
    return resolved


def _resolve(
    template: str,
    layers: Sequence[Mapping[str, str]],
    stack: tuple[str, ...],
    references: list[str],
    defaulted: list[str],
) -> str:
    pieces: list[str] = []
    for part in parse_template(template):
        if isinstance(part, str):
            pieces.append(part)
            continue
        name = part.name
        path = stack + (name,)
        if name in stack:
            raise CycleError(path)
        if name not in references:
            references.append(name)
        raw = _lookup(layers, name)
        if part.default is not None and (raw is None or raw == ""):
            if name not in defaulted:
                defaulted.append(name)
            pieces.append(_resolve(part.default, layers, path, references, defaulted))
        elif raw is None:
            raise MissingKeyError(name, path)
        else:
            pieces.append(_resolve(raw, layers, path, references, defaulted))
    return "".join(pieces)


def _lookup(layers: Sequence[Mapping[str, str]], name: str) -> str | None:
    for layer in reversed(layers):
        if name in layer:
            return layer[name]
    return None


def _check_str(value: object, label: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be str, not {type(value).__name__}")


def _check_layers(layers: object) -> None:
    if not isinstance(layers, (list, tuple)):
        raise TypeError(f"layers must be a list or tuple of mappings, not {type(layers).__name__}")
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layers[{index}] must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str):
                raise TypeError(f"layers[{index}] key must be str, not {type(key).__name__}")
            if _NAME_RE.fullmatch(key) is None:
                raise ValueError(f"layers[{index}] has invalid variable name {key!r}")
            if not isinstance(value, str):
                raise TypeError(
                    f"layers[{index}][{key!r}] must be str, not {type(value).__name__}"
                )
