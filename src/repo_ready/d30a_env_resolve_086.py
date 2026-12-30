"""Resolve layered environment variable templates with ``${VAR:-default}``.

Pure standard library.  A template is text that may contain references:

- ``${NAME}`` - the value of ``NAME``; missing ``NAME`` is a diagnostic;
- ``${NAME:-default}`` - the value of ``NAME`` when it is set and non-empty,
  otherwise ``default``.  ``default`` is itself a template, so references may
  nest: ``${A:-${B:-fallback}}``.

A ``$`` that is not followed by ``{`` is literal text, and a ``}`` outside a
default is literal text.  Inside a default, a ``}`` closes the default.

Layers
------
``layers`` is a list or tuple of mappings of variable names to template text.
Later layers override earlier ones.  The value a reference finds is itself a
template and is resolved in turn, so a layer may refer to other variables.

Errors
------
Malformed input (wrong types, invalid names, unparsable templates, unterminated
defaults, nesting deeper than :data:`MAX_REFERENCE_DEPTH`) raises
:class:`EnvTemplateError`, a :class:`ValueError`.  Resolution problems are
:class:`EnvResolutionError` subclasses when a single value is resolved by
:func:`resolve_value`.  :func:`resolve_env` reports them as
:class:`ResolutionDiagnostic` records instead and omits the affected key:

- ``"missing"``: a reference without a default names an unset variable;
- ``"cycle"``: a variable refers back to itself through the chain;
- ``"too_deep"``: the chain of references is longer than
  :data:`MAX_REFERENCE_DEPTH`.

Output is deterministic: resolved values are sorted by name and diagnostics
are sorted by ``(key, kind, variable, chain)``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "MAX_REFERENCE_DEPTH",
    "CyclicReferenceError",
    "EnvResolution",
    "EnvResolutionError",
    "EnvTemplateError",
    "MissingVariableError",
    "ReferenceDepthError",
    "ReferenceNode",
    "ResolutionDiagnostic",
    "TemplateNode",
    "TextNode",
    "parse_template",
    "resolve_env",
    "resolve_value",
]

MAX_REFERENCE_DEPTH = 64
"""Maximum reference chain length and maximum nesting of defaults."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_KINDS = ("missing", "cycle", "too_deep")


class EnvTemplateError(ValueError):
    """Malformed template text, variable name, or layer/template argument."""


class EnvResolutionError(Exception):
    """A single value could not be resolved.

    ``variable`` is the name that failed and ``chain`` is the reference path
    from the outermost template to ``variable``, inclusive.
    """

    kind = ""

    def __init__(self, variable: str, chain: tuple[str, ...]) -> None:
        self.variable = variable
        self.chain = chain
        super().__init__(f"{self._describe()}: {' -> '.join(chain)}")

    def _describe(self) -> str:
        return f"{self.kind} reference to {self.variable!r}"


class MissingVariableError(EnvResolutionError):
    """A reference without a default names a variable that is not set."""

    kind = "missing"


class CyclicReferenceError(EnvResolutionError):
    """A variable refers back to itself through the reference chain."""

    kind = "cycle"


class ReferenceDepthError(EnvResolutionError):
    """The reference chain is longer than :data:`MAX_REFERENCE_DEPTH`."""

    kind = "too_deep"


@dataclass(frozen=True)
class TextNode:
    """Literal text in a template."""

    text: str


@dataclass(frozen=True)
class ReferenceNode:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when there is no ``:-`` part, and otherwise the
    parsed default template (possibly empty).
    """

    name: str
    default: tuple[TemplateNode, ...] | None


TemplateNode = Union[TextNode, ReferenceNode]


@dataclass(frozen=True)
class ResolutionDiagnostic:
    """A problem that stopped the value of ``key`` from resolving."""

    key: str
    kind: str
    variable: str
    chain: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise EnvTemplateError(f"unknown diagnostic kind: {self.kind!r}")

    @property
    def message(self) -> str:
        """Human-readable description of the problem."""
        if self.kind == "missing":
            what = f"variable {self.variable!r} is not set and has no default"
        elif self.kind == "cycle":
            what = f"variable {self.variable!r} refers to itself"
        else:
            what = f"reference chain exceeds {MAX_REFERENCE_DEPTH} levels"
        return f"{self.key}: {what} (via {' -> '.join(self.chain)})"


@dataclass(frozen=True)
class EnvResolution:
    """Result of :func:`resolve_env`.

    ``values`` holds ``(name, resolved_value)`` pairs sorted by name and
    ``diagnostics`` holds the unresolved keys' problems, sorted.
    """

    values: tuple[tuple[str, str], ...]
    diagnostics: tuple[ResolutionDiagnostic, ...]

    @property
    def ok(self) -> bool:
        """True when no diagnostics were produced."""
        return not self.diagnostics

    def as_dict(self) -> dict[str, str]:
        """Return the resolved values as a new dict."""
        return dict(self.values)


@dataclass(frozen=True)
class _Layered:
    """A parsed layer value: its raw text and its parsed template."""

    raw: str
    template: tuple[TemplateNode, ...]


# ---------------------------------------------------------------- validation


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{what} must be str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvTemplateError(f"invalid variable name in {what}: {name!r}")
    return name


def _check_text(text: object, what: str) -> str:
    if not isinstance(text, str):
        raise TypeError(f"{what} must be str, not {type(text).__name__}")
    return text


def _check_mapping(mapping: object, what: str) -> Mapping[object, object]:
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{what} must be a mapping, not {type(mapping).__name__}")
    return mapping


def _parse_layers(layers: object) -> tuple[dict[str, _Layered], ...]:
    if not isinstance(layers, (list, tuple)):
        raise TypeError(f"layers must be a list or tuple, not {type(layers).__name__}")
    parsed: list[dict[str, _Layered]] = []
    for index, layer in enumerate(layers):
        what = f"layers[{index}]"
        table: dict[str, _Layered] = {}
        for name, raw in _check_mapping(layer, what).items():
            _check_name(name, f"{what} key")
            text = _check_text(raw, f"{what}[{name!r}]")
            table[name] = _Layered(text, parse_template(text))
        parsed.append(table)
    return tuple(parsed)


# ------------------------------------------------------------------- parsing


def parse_template(text: str) -> tuple[TemplateNode, ...]:
    """Parse template text into nodes.

    Raises :class:`TypeError` for a non-string and :class:`EnvTemplateError`
    for malformed text.
    """
    _check_text(text, "template")
    nodes, _ = _parse(text, 0, nested=False, depth=0)
    return nodes


def _parse(
    text: str, pos: int, nested: bool, depth: int
) -> tuple[tuple[TemplateNode, ...], int]:
    nodes: list[TemplateNode] = []
    start = pos
    length = len(text)

    def flush(upto: int) -> None:
        if upto > start:
            nodes.append(TextNode(text[start:upto]))

    while pos < length:
        if text.startswith("${", pos):
            flush(pos)
            name_match = _NAME_RE.match(text, pos + 2)
            if name_match is None:
                raise EnvTemplateError(f"invalid variable name at offset {pos}")
            name = name_match.group()
            after = name_match.end()
            if text.startswith("}", after):
                nodes.append(ReferenceNode(name, None))
                pos = start = after + 1
                continue
            if text.startswith(":-", after):
                if depth + 1 > MAX_REFERENCE_DEPTH:
                    raise EnvTemplateError(
                        f"defaults nested deeper than {MAX_REFERENCE_DEPTH} at offset {pos}"
                    )
                default, pos = _parse(text, after + 2, nested=True, depth=depth + 1)
                nodes.append(ReferenceNode(name, default))
                start = pos
                continue
            raise EnvTemplateError(
                f"expected ':-' or '}}' after {name!r} at offset {after}"
            )
        if nested and text[pos] == "}":
            flush(pos)
            return tuple(nodes), pos + 1
        pos += 1
    if nested:
        raise EnvTemplateError("unterminated default: missing '}'")
    flush(pos)
    return tuple(nodes), pos


# ----------------------------------------------------------------- resolving


def _evaluate(
    nodes: tuple[TemplateNode, ...],
    layers: tuple[dict[str, _Layered], ...],
    stack: tuple[str, ...],
) -> str:
    parts: list[str] = []
    for node in nodes:
        if isinstance(node, TextNode):
            parts.append(node.text)
        else:
            parts.append(_evaluate_reference(node, layers, stack))
    return "".join(parts)


def _evaluate_reference(
    node: ReferenceNode,
    layers: tuple[dict[str, _Layered], ...],
    stack: tuple[str, ...],
) -> str:
    name = node.name
    chain = stack + (name,)
    if name in stack:
        raise CyclicReferenceError(name, chain)
    if len(stack) >= MAX_REFERENCE_DEPTH:
        raise ReferenceDepthError(name, chain)

    found: _Layered | None = None
    for layer in reversed(layers):
        if name in layer:
            found = layer[name]
            break
    # POSIX ``:-`` semantics: an empty value counts as unset when a default
    # is given.
    if found is not None and (found.raw != "" or node.default is None):
        return _evaluate(found.template, layers, chain)
    if node.default is not None:
        return _evaluate(node.default, layers, chain)
    raise MissingVariableError(name, chain)


def resolve_value(template: str, layers: list | tuple = ()) -> str:
    """Resolve one template against ``layers``.

    Raises :class:`MissingVariableError`, :class:`CyclicReferenceError` or
    :class:`ReferenceDepthError` when a reference cannot be resolved.
    """
    parsed = parse_template(template)
    return _evaluate(parsed, _parse_layers(layers), ())


def resolve_env(
    templates: Mapping[str, str], layers: list | tuple = ()
) -> EnvResolution:
    """Resolve every template in ``templates`` against ``layers``.

    Keys whose value cannot be resolved are left out of ``values`` and
    reported in ``diagnostics`` instead.  Malformed input raises
    :class:`TypeError` or :class:`EnvTemplateError` before any resolution.
    """
    _check_mapping(templates, "templates")
    parsed_templates: dict[str, tuple[TemplateNode, ...]] = {}
    for name, text in templates.items():
        _check_name(name, "templates key")
        parsed_templates[name] = parse_template(_check_text(text, f"templates[{name!r}]"))
    parsed_layers = _parse_layers(layers)

    values: list[tuple[str, str]] = []
    diagnostics: list[ResolutionDiagnostic] = []
    for key in sorted(parsed_templates):
        try:
            resolved = _evaluate(parsed_templates[key], parsed_layers, ())
        except EnvResolutionError as exc:
            diagnostics.append(
                ResolutionDiagnostic(key, exc.kind, exc.variable, exc.chain)
            )
        else:
            values.append((key, resolved))
    diagnostics.sort(key=lambda d: (d.key, d.kind, d.variable, d.chain))
    return EnvResolution(tuple(values), tuple(diagnostics))
