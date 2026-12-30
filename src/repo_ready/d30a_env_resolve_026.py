"""Resolve layered environment variable templates of the form ``${VAR:-default}``.

Templates are plain strings. ``${NAME}`` expands to the value of ``NAME`` and
``${NAME:-default}`` falls back to ``default`` when ``NAME`` is unavailable.
Defaults may themselves contain references. A ``$`` that is not followed by
``{`` is literal text, and a ``}`` outside a reference is literal text.

Resolution sources, in priority order:

1. The merged template layers. Layers are ordered from lowest to highest
   precedence, so a key in a later layer overrides the same key in an earlier
   layer. Each template value is itself expanded.
2. The explicit ``environ`` mapping (never ``os.environ``, so results are
   deterministic).
3. The reference's default, if one was written.

A reference that matches none of these is *missing*. It expands to the empty
string and is reported in ``ResolveResult.missing``; with ``strict=True`` it
raises :class:`MissingKeyError` instead. Circular references raise
:class:`EnvCycleError` with the cycle path.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

__all__ = [
    "MAX_CHAIN_DEPTH",
    "EnvCycleError",
    "EnvResolveError",
    "EnvTemplateError",
    "Literal",
    "MissingKey",
    "MissingKeyError",
    "Reference",
    "ResolveResult",
    "Template",
    "parse_template",
    "resolve_env",
]

MAX_CHAIN_DEPTH = 128
"""Maximum number of nested key expansions before resolution is refused."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for environment template resolution failures."""


class EnvTemplateError(EnvResolveError):
    """A template string or an environment name is malformed."""


class EnvCycleError(EnvResolveError):
    """Resolution revisited a key that is still being expanded."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("circular environment reference: " + " -> ".join(cycle))


class MissingKeyError(EnvResolveError):
    """Strict resolution found references with no value and no default."""

    def __init__(self, missing: tuple[MissingKey, ...]) -> None:
        self.missing = missing
        details = ", ".join(f"{m.name} (referenced by {m.referenced_by})" for m in missing)
        super().__init__("missing environment keys: " + details)


@dataclass(frozen=True, order=True)
class MissingKey:
    """A reference that could not be resolved, and the key that contained it."""

    name: str
    referenced_by: str

    def __post_init__(self) -> None:
        _check_name(self.name, "name")
        _check_name(self.referenced_by, "referenced_by")


@dataclass(frozen=True)
class Literal:
    """Literal text inside a template."""

    text: str

    def __post_init__(self) -> None:
        _check_str(self.text, "text")


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when no default was written. An empty default
    (``${name:-}``) is a :class:`Template` with no nodes.
    """

    name: str
    default: Template | None = None

    def __post_init__(self) -> None:
        _check_name(self.name, "name")
        if self.default is not None and not isinstance(self.default, Template):
            raise TypeError("default must be a Template or None")


@dataclass(frozen=True)
class Template:
    """A parsed template: an ordered tuple of literals and references."""

    nodes: tuple[Literal | Reference, ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.nodes, tuple):
            raise TypeError("nodes must be a tuple")
        for node in self.nodes:
            if not isinstance(node, (Literal, Reference)):
                raise TypeError("nodes must contain Literal or Reference items")


@dataclass(frozen=True)
class ResolveResult:
    """Outcome of :func:`resolve_env`.

    ``values`` holds ``(key, value)`` pairs sorted by key. ``missing`` is sorted
    and free of duplicates.
    """

    values: tuple[tuple[str, str], ...]
    missing: tuple[MissingKey, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.values, tuple) or not isinstance(self.missing, tuple):
            raise TypeError("values and missing must be tuples")
        for pair in self.values:
            if not (isinstance(pair, tuple) and len(pair) == 2):
                raise TypeError("values must contain (key, value) pairs")
            _check_name(pair[0], "key")
            _check_str(pair[1], "value")
        for item in self.missing:
            if not isinstance(item, MissingKey):
                raise TypeError("missing must contain MissingKey items")

    def as_dict(self) -> dict[str, str]:
        """Return the resolved values as a dictionary."""
        return dict(self.values)


def _check_str(value: object, label: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, got {type(value).__name__}")


def _check_name(value: object, label: str) -> None:
    _check_str(value, label)
    if _NAME_RE.fullmatch(value) is None:  # type: ignore[arg-type]
        raise EnvTemplateError(f"{label} is not a valid environment name: {value!r}")


def _parse_nodes(text: str, pos: int, nested: bool) -> tuple[tuple[Literal | Reference, ...], int]:
    """Parse nodes starting at ``pos``.

    When ``nested`` is true (inside a default), parsing stops at the unmatched
    ``}`` and returns its index. Otherwise parsing runs to the end of ``text``.
    """
    nodes: list[Literal | Reference] = []
    buf: list[str] = []
    i = pos
    while i < len(text):
        ch = text[i]
        if ch == "$" and i + 1 < len(text) and text[i + 1] == "{":
            if buf:
                nodes.append(Literal("".join(buf)))
                buf = []
            ref, i = _parse_reference(text, i + 2)
            nodes.append(ref)
        elif ch == "}" and nested:
            break
        else:
            buf.append(ch)
            i += 1
    else:
        if nested:
            raise EnvTemplateError(f"unclosed '${{' default starting near position {pos}")
    if buf:
        nodes.append(Literal("".join(buf)))
    return tuple(nodes), i


def _parse_reference(text: str, pos: int) -> tuple[Reference, int]:
    """Parse a reference whose name starts at ``pos`` (just after ``${``)."""
    match = _NAME_RE.match(text, pos)
    if match is None:
        raise EnvTemplateError(f"invalid or missing variable name at position {pos}")
    name = match.group(0)
    end = match.end()
    if end < len(text) and text[end] == "}":
        return Reference(name), end + 1
    if text.startswith(":-", end):
        nodes, close = _parse_nodes(text, end + 2, nested=True)
        return Reference(name, Template(nodes)), close + 1
    raise EnvTemplateError(f"unterminated or malformed reference '${{{name}' at position {pos}")


def parse_template(text: str) -> Template:
    """Parse a template string into a :class:`Template`.

    Raises ``TypeError`` for a non-string argument and :class:`EnvTemplateError`
    for malformed references.
    """
    _check_str(text, "text")
    nodes, _ = _parse_nodes(text, 0, nested=False)
    return Template(nodes)


def _check_layers(layers: object) -> list[dict[str, str]]:
    if not isinstance(layers, (list, tuple)):
        raise TypeError("layers must be a list or tuple of mappings")
    checked: list[dict[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        checked.append(_check_mapping(layer, f"layer {index}"))
    return checked


def _check_mapping(mapping: Mapping[object, object], label: str) -> dict[str, str]:
    checked: dict[str, str] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise TypeError(f"{label} keys must be str, got {type(key).__name__}")
        _check_name(key, f"{label} key")
        _check_str(value, f"{label} value for {key}")
        checked[key] = value
    return checked


class _Resolver:
    def __init__(self, templates: dict[str, Template], environ: dict[str, str]) -> None:
        self._templates = templates
        self._environ = environ
        self._cache: dict[str, str] = {}
        self._missing: set[MissingKey] = set()

    def run(self) -> ResolveResult:
        for name in sorted(self._templates):
            self._expand_key(name, ())
        values = tuple((name, self._cache[name]) for name in sorted(self._cache))
        return ResolveResult(values=values, missing=tuple(sorted(self._missing)))

    def _expand_key(self, name: str, stack: tuple[str, ...]) -> str:
        if name in self._cache:
            return self._cache[name]
        if name in stack:
            cycle = stack[stack.index(name):] + (name,)
            raise EnvCycleError(cycle)
        if len(stack) >= MAX_CHAIN_DEPTH:
            raise EnvResolveError(f"reference chain deeper than {MAX_CHAIN_DEPTH} at {name}")
        value = self._render(self._templates[name], stack + (name,), name)
        self._cache[name] = value
        return value

    def _render(self, template: Template, stack: tuple[str, ...], owner: str) -> str:
        parts: list[str] = []
        for node in template.nodes:
            if isinstance(node, Literal):
                parts.append(node.text)
            else:
                parts.append(self._reference(node, stack, owner))
        return "".join(parts)

    def _reference(self, ref: Reference, stack: tuple[str, ...], owner: str) -> str:
        if ref.name in self._templates:
            return self._expand_key(ref.name, stack)
        if ref.name in self._environ:
            return self._environ[ref.name]
        if ref.default is not None:
            return self._render(ref.default, stack, owner)
        self._missing.add(MissingKey(ref.name, owner))
        return ""


def resolve_env(
    layers: Sequence[Mapping[str, str]],
    environ: Mapping[str, str] | None = None,
    *,
    strict: bool = False,
) -> ResolveResult:
    """Resolve layered environment templates.

    ``layers`` is a list or tuple of mappings from variable name to template,
    ordered from lowest to highest precedence. ``environ`` is an optional
    mapping of plain values used for names that no layer defines; ``None``
    means no extra values. An empty ``layers`` gives an empty result.

    With ``strict=True``, any missing reference raises :class:`MissingKeyError`.
    Circular references always raise :class:`EnvCycleError`.

    Raises ``TypeError`` for wrongly typed arguments and
    :class:`EnvResolveError` (or a subclass) for invalid content.
    """
    checked_layers = _check_layers(layers)
    if environ is None:
        checked_environ: dict[str, str] = {}
    elif isinstance(environ, Mapping):
        checked_environ = _check_mapping(environ, "environ")
    else:
        raise TypeError("environ must be a mapping or None")
    if not isinstance(strict, bool):
        raise TypeError("strict must be a bool")

    merged: dict[str, Template] = {}
    for layer in checked_layers:
        for name, text in layer.items():
            merged[name] = parse_template(text)

    result = _Resolver(merged, checked_environ).run()
    if strict and result.missing:
        raise MissingKeyError(result.missing)
    return result
