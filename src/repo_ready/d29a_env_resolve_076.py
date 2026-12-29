"""Resolve layered environment variable templates of the form ``${VAR:-default}``.

Public API
----------
:func:`resolve_env` resolves a mapping of template strings (name -> template)
against optional lower-precedence *layers*.  :func:`expand_template` expands a
single template string.

Syntax
    ``${NAME}``            value of ``NAME``; missing is an error.
    ``${NAME:-default}``   value of ``NAME`` or ``default`` when it is unresolved.
    ``default`` may itself contain references.  A bare ``$`` or ``}`` is
    literal text.  ``$$`` is not an escape.

Lookup order for a reference ``NAME``
    1. ``templates`` (the definitions being resolved; their values are expanded).
    2. ``layers`` in the order given; the first layer that defines ``NAME`` wins.
    3. the ``:-`` default, if one was written.
    4. otherwise ``NAME`` is recorded as missing.

Guarantees
    * Every template and every layer entry is parsed and validated, even when it
      cannot influence the result.
    * A reference that re-enters a name already being expanded raises
      :class:`EnvCycleError` with the full reference path.
    * All missing names of one call are collected and reported together in a
      single :class:`EnvMissingKeyError`, sorted by name.
    * Output is a plain ``dict`` sorted by key; the function is deterministic
      and has no side effects.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "MAX_DEPTH_LIMIT",
    "EnvCycleError",
    "EnvLookupDiagnostic",
    "EnvMissingKeyError",
    "EnvTemplateError",
    "expand_template",
    "resolve_env",
]

DEFAULT_MAX_DEPTH = 32
MAX_DEPTH_LIMIT = 200
_TOP_LEVEL = "<template>"

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvTemplateError(ValueError):
    """A template or layer record is malformed, or resolution exceeded a limit."""


class EnvCycleError(EnvTemplateError):
    """A reference re-enters a name that is already being expanded."""

    def __init__(self, path: tuple[str, ...]) -> None:
        self.path = path
        super().__init__("cyclic environment reference: " + " -> ".join(path))


@dataclass(frozen=True)
class EnvLookupDiagnostic:
    """One missing name and the names whose templates referenced it."""

    name: str
    referenced_by: tuple[str, ...]


class EnvMissingKeyError(EnvTemplateError):
    """One or more referenced names are unset and have no default."""

    def __init__(self, missing: tuple[EnvLookupDiagnostic, ...]) -> None:
        self.missing = missing
        parts = [f"{d.name} (referenced by {', '.join(d.referenced_by)})" for d in missing]
        super().__init__("missing environment keys: " + "; ".join(parts))

    @property
    def keys(self) -> tuple[str, ...]:
        """Sorted names that were missing."""
        return tuple(d.name for d in self.missing)


@dataclass(frozen=True)
class _Literal:
    text: str


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[_Node, ...] | None


_Node = Union[_Literal, _Ref]


def _check_name(name: object, where: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{where}: name must be str, got {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvTemplateError(f"{where}: invalid environment variable name {name!r}")
    return name


def _check_text(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{where}: value must be str, got {type(value).__name__}")
    return value


def _check_max_depth(max_depth: object) -> int:
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError(f"max_depth must be int, got {type(max_depth).__name__}")
    if not 1 <= max_depth <= MAX_DEPTH_LIMIT:
        raise ValueError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}, got {max_depth}")
    return max_depth


def _parse(template: str, pos: int, nested: bool, where: str) -> tuple[list[_Node], int]:
    """Parse ``template`` from ``pos``; in a default, stop before the closing ``}``."""
    nodes: list[_Node] = []
    buf: list[str] = []
    n = len(template)
    i = pos
    while i < n:
        if template.startswith("${", i):
            if buf:
                nodes.append(_Literal("".join(buf)))
                buf = []
            match = _NAME_RE.match(template, i + 2)
            if match is None:
                raise EnvTemplateError(f"{where}: malformed reference at offset {i}")
            name = match.group(0)
            j = match.end()
            if j < n and template[j] == "}":
                nodes.append(_Ref(name, None))
                i = j + 1
            elif template.startswith(":-", j):
                default, k = _parse(template, j + 2, True, where)
                # _parse only returns when it stopped on a closing brace.
                nodes.append(_Ref(name, tuple(default)))
                i = k + 1
            else:
                raise EnvTemplateError(f"{where}: malformed reference at offset {i}")
        elif nested and template[i] == "}":
            if buf:
                nodes.append(_Literal("".join(buf)))
            return nodes, i
        else:
            buf.append(template[i])
            i += 1
    if nested:
        raise EnvTemplateError(f"{where}: unterminated default at offset {pos}")
    if buf:
        nodes.append(_Literal("".join(buf)))
    return nodes, i


def _parse_template(template: str, where: str) -> tuple[_Node, ...]:
    nodes, _ = _parse(template, 0, False, where)
    return tuple(nodes)


class _Resolver:
    def __init__(
        self,
        templates: dict[str, tuple[_Node, ...]],
        layers: list[dict[str, tuple[_Node, ...]]],
        max_depth: int,
    ) -> None:
        self._templates = templates
        self._layers = layers
        self._max_depth = max_depth
        self._missing: dict[str, set[str]] = {}

    def evaluate(self, nodes: tuple[_Node, ...], stack: tuple[str, ...]) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, _Literal):
                parts.append(node.text)
            else:
                parts.append(self._resolve(node, stack))
        return "".join(parts)

    def _resolve(self, ref: _Ref, stack: tuple[str, ...]) -> str:
        name = ref.name
        if name in stack:
            raise EnvCycleError((*stack[stack.index(name):], name))
        if len(stack) >= self._max_depth:
            raise EnvTemplateError(
                f"reference depth exceeds max_depth={self._max_depth} at {name!r}"
            )
        inner = (*stack, name)
        if name in self._templates:
            return self.evaluate(self._templates[name], inner)
        for layer in self._layers:
            if name in layer:
                return self.evaluate(layer[name], inner)
        if ref.default is not None:
            # Defaults are expanded with the name on the stack, so a default that
            # refers back to its own name is reported as a cycle.
            return self.evaluate(ref.default, inner)
        referrer = stack[-1] if stack else _TOP_LEVEL
        self._missing.setdefault(name, set()).add(referrer)
        return ""

    def raise_if_missing(self) -> None:
        if self._missing:
            diagnostics = tuple(
                EnvLookupDiagnostic(name, tuple(sorted(self._missing[name])))
                for name in sorted(self._missing)
            )
            raise EnvMissingKeyError(diagnostics)


def _parse_layers(layers: Sequence[Mapping[str, str]] | None) -> list[dict[str, tuple[_Node, ...]]]:
    if layers is None:
        return []
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, got {type(layers).__name__}")
    parsed: list[dict[str, tuple[_Node, ...]]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layers[{index}] must be a mapping, got {type(layer).__name__}")
        entries: dict[str, tuple[_Node, ...]] = {}
        for key, value in layer.items():
            where = f"layers[{index}]"
            name = _check_name(key, where)
            text = _check_text(value, f"{where}[{name!r}]")
            entries[name] = _parse_template(text, f"{where}[{name!r}]")
        parsed.append(entries)
    return parsed


def resolve_env(
    templates: Mapping[str, str],
    layers: Sequence[Mapping[str, str]] | None = None,
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> dict[str, str]:
    """Resolve every template in ``templates`` and return ``{name: value}`` sorted by name.

    ``templates`` maps names to template strings.  ``layers`` are lower-precedence
    mappings of name to template string, searched in order (first wins).  ``None``
    means no layers.  Raises :class:`TypeError` for wrong types, :class:`ValueError`
    for an invalid ``max_depth``, :class:`EnvTemplateError` for malformed records or
    depth overflow, :class:`EnvCycleError` for cycles, and
    :class:`EnvMissingKeyError` for unresolved names.
    """
    if not isinstance(templates, Mapping):
        raise TypeError(f"templates must be a mapping, got {type(templates).__name__}")
    depth = _check_max_depth(max_depth)
    parsed_templates: dict[str, tuple[_Node, ...]] = {}
    for key, value in templates.items():
        name = _check_name(key, "templates")
        text = _check_text(value, f"templates[{name!r}]")
        parsed_templates[name] = _parse_template(text, f"templates[{name!r}]")
    parsed_layers = _parse_layers(layers)

    resolver = _Resolver(parsed_templates, parsed_layers, depth)
    result: dict[str, str] = {}
    for name in sorted(parsed_templates):
        result[name] = resolver.evaluate(parsed_templates[name], (name,))
    resolver.raise_if_missing()
    return result


def expand_template(
    template: str,
    layers: Sequence[Mapping[str, str]] | None = None,
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> str:
    """Expand one template string against ``layers`` (see :func:`resolve_env`)."""
    text = _check_text(template, "template")
    depth = _check_max_depth(max_depth)
    parsed = _parse_template(text, "template")
    resolver = _Resolver({}, _parse_layers(layers), depth)
    value = resolver.evaluate(parsed, ())
    resolver.raise_if_missing()
    return value
