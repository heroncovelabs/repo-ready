"""Resolve layered environment variable templates with ``${VAR:-default}`` syntax.

Grammar (stdlib only, no evaluation of code):

- ``${NAME}`` is replaced by the value of ``NAME``; it is an error when no
  layer defines ``NAME`` (see :class:`MissingEnvKeyError`).
- ``${NAME:-default}`` falls back to ``default`` when ``NAME`` is unset.  The
  default is itself a template, so ``${A:-${B:-x}}`` is valid.  Defaults are
  only expanded when they are used, so an unused default may reference
  missing keys without failing.
- ``NAME`` matches ``[A-Za-z_][A-Za-z0-9_]*``.  A ``$`` that does not start
  ``${`` is literal text, and there is no escape sequence.
- Layers are searched in order and the first layer holding a non-empty value
  for ``NAME`` wins; an empty string counts as unset, as in POSIX ``:-``.
- A value found in a layer is a template too and is expanded in turn.  A
  variable that (directly or indirectly) refers to itself raises
  :class:`CyclicEnvReferenceError`.

Results are deterministic: reference and default lists are sorted tuples.
Invalid arguments raise ``TypeError`` (wrong type) or ``ValueError`` (wrong
content); template problems raise subclasses of :class:`EnvResolveError`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "MAX_NESTING_DEPTH",
    "CyclicEnvReferenceError",
    "EnvResolution",
    "EnvResolveError",
    "MissingEnvKeyError",
    "TemplateSyntaxError",
    "resolve_env_template",
    "resolve_env_templates",
]

MAX_NESTING_DEPTH = 64
"""Maximum nesting of defaults and of variable-to-variable references."""

_NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
_NAME_RE = re.compile(_NAME_PATTERN)
_FULL_NAME_RE = re.compile(rf"\A{_NAME_PATTERN}\Z")


class EnvResolveError(ValueError):
    """Base class for template resolution failures."""


class TemplateSyntaxError(EnvResolveError):
    """A template or a layered value is malformed."""


class MissingEnvKeyError(EnvResolveError):
    """A variable without a default is not defined in any layer.

    ``name`` is the missing variable and ``chain`` lists the variables whose
    values led to the reference, outermost first (empty for a direct use).
    """

    def __init__(self, name: str, chain: tuple[str, ...]) -> None:
        self.name = name
        self.chain = chain
        via = f" (referenced via {' -> '.join(chain)})" if chain else ""
        super().__init__(f"missing environment key {name!r}{via}")


class CyclicEnvReferenceError(EnvResolveError):
    """Variable references form a cycle.  ``cycle`` starts and ends with the repeated name."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__(f"cyclic environment reference: {' -> '.join(cycle)}")


@dataclass(frozen=True)
class EnvResolution:
    """Result of resolving one template.

    ``value`` is the expanded text.  ``references`` holds every variable name
    looked up (sorted, unique).  ``defaulted`` holds the names that fell back
    to their ``:-`` default (sorted, unique).
    """

    value: str
    references: tuple[str, ...]
    defaulted: tuple[str, ...]


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[object, ...] | None


def _check_name(name: object, what: str) -> None:
    if not isinstance(name, str):
        raise TypeError(f"{what} must be str, not {type(name).__name__}")
    if not _FULL_NAME_RE.match(name):
        raise ValueError(f"{what} {name!r} is not a valid variable name")


def _check_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if not isinstance(layers, (list, tuple)):
        raise TypeError(f"layers must be a list or tuple, not {type(layers).__name__}")
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layers[{index}] must be a Mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            _check_name(key, f"layers[{index}] key")
            if not isinstance(value, str):
                raise TypeError(
                    f"layers[{index}][{key!r}] must be str, not {type(value).__name__}"
                )
        checked.append(layer)
    return tuple(checked)


def _parse(text: str, pos: int, depth: int, in_default: bool) -> tuple[list[object], int]:
    """Parse ``text`` from ``pos``; inside a default, stop before the closing ``}``."""
    nodes: list[object] = []
    length = len(text)
    literal_start = pos

    def flush(end: int) -> None:
        if end > literal_start:
            nodes.append(text[literal_start:end])

    while pos < length:
        if in_default and text[pos] == "}":
            break
        if not text.startswith("${", pos):
            pos += 1
            continue
        flush(pos)
        if depth + 1 > MAX_NESTING_DEPTH:
            raise TemplateSyntaxError(f"placeholders nested deeper than {MAX_NESTING_DEPTH} at index {pos}")
        match = _NAME_RE.match(text, pos + 2)
        if match is None:
            raise TemplateSyntaxError(f"invalid variable name at index {pos + 2}")
        name = match.group()
        after = match.end()
        if after >= length:
            raise TemplateSyntaxError(f"unterminated placeholder for {name!r} at index {pos}")
        if text[after] == "}":
            nodes.append(_Ref(name, None))
            pos = after + 1
        elif text.startswith(":-", after):
            default, end = _parse(text, after + 2, depth + 1, True)
            if end >= length or text[end] != "}":
                raise TemplateSyntaxError(f"unterminated default for {name!r} at index {pos}")
            nodes.append(_Ref(name, tuple(default)))
            pos = end + 1
        else:
            raise TemplateSyntaxError(f"expected '}}' or ':-' after {name!r} at index {after}")
        literal_start = pos
    flush(pos)
    return nodes, pos


class _Context:
    def __init__(self, layers: tuple[Mapping[str, str], ...]) -> None:
        self.layers = layers
        self.references: set[str] = set()
        self.defaulted: set[str] = set()

    def lookup(self, name: str) -> str | None:
        for layer in self.layers:
            value = layer.get(name)
            if value:
                return value
        return None


def _expand_nodes(nodes: Sequence[object], ctx: _Context, stack: tuple[str, ...]) -> str:
    parts: list[str] = []
    for node in nodes:
        if isinstance(node, str):
            parts.append(node)
        else:
            assert isinstance(node, _Ref)
            parts.append(_resolve_ref(node, ctx, stack))
    return "".join(parts)


def _expand_text(text: str, ctx: _Context, stack: tuple[str, ...]) -> str:
    try:
        nodes, _ = _parse(text, 0, 0, False)
    except TemplateSyntaxError as exc:
        if not stack:
            raise
        raise TemplateSyntaxError(f"invalid template for {stack[-1]!r}: {exc}") from None
    return _expand_nodes(nodes, ctx, stack)


def _resolve_ref(ref: _Ref, ctx: _Context, stack: tuple[str, ...]) -> str:
    name = ref.name
    ctx.references.add(name)
    if name in stack:
        start = stack.index(name)
        raise CyclicEnvReferenceError(stack[start:] + (name,))
    if len(stack) + 1 > MAX_NESTING_DEPTH:
        raise EnvResolveError(f"variable references nested deeper than {MAX_NESTING_DEPTH}")
    value = ctx.lookup(name)
    if value is not None:
        return _expand_text(value, ctx, stack + (name,))
    if ref.default is None:
        raise MissingEnvKeyError(name, stack)
    ctx.defaulted.add(name)
    return _expand_nodes(ref.default, ctx, stack)


def _resolve(template: str, layers: tuple[Mapping[str, str], ...], stack: tuple[str, ...]) -> EnvResolution:
    ctx = _Context(layers)
    value = _expand_text(template, ctx, stack)
    return EnvResolution(
        value=value,
        references=tuple(sorted(ctx.references)),
        defaulted=tuple(sorted(ctx.defaulted)),
    )


def resolve_env_template(template: str, layers: Sequence[Mapping[str, str]]) -> EnvResolution:
    """Expand ``${VAR}`` and ``${VAR:-default}`` placeholders in ``template``.

    ``layers`` is a list or tuple of mappings searched in order; the first
    non-empty match wins.  Raises ``TypeError`` for wrongly typed arguments,
    ``ValueError`` for invalid variable names, :class:`TemplateSyntaxError`
    for malformed templates, :class:`MissingEnvKeyError` for undefined keys
    without defaults and :class:`CyclicEnvReferenceError` for reference cycles.
    """
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    checked = _check_layers(layers)
    return _resolve(template, checked, ())


def resolve_env_templates(
    templates: Mapping[str, str],
    layers: Sequence[Mapping[str, str]] = (),
) -> tuple[tuple[str, EnvResolution], ...]:
    """Resolve every template in ``templates`` and return ``(name, resolution)`` pairs sorted by name.

    Each template may reference the other templates by name; they are searched
    as the first layer, followed by ``layers``.  A template that refers back to
    itself, directly or through others, raises :class:`CyclicEnvReferenceError`.
    """
    if not isinstance(templates, Mapping):
        raise TypeError(f"templates must be a Mapping, not {type(templates).__name__}")
    for key, value in templates.items():
        _check_name(key, "template name")
        if not isinstance(value, str):
            raise TypeError(f"template {key!r} must be str, not {type(value).__name__}")
    checked = _check_layers(layers)
    stacked = (dict(templates), *checked)
    results = []
    for name in sorted(templates):
        results.append((name, _resolve(templates[name], stacked, (name,))))
    return tuple(results)
