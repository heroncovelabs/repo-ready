"""Resolve layered environment variable templates.

Templates use the shell-like forms ``${NAME}`` and ``${NAME:-default}``.
Values in the environment mapping are themselves templates, so they may
reference other variables.  A default may contain further references, which
lets layers fall back to one another.

- ``${NAME}`` resolves to the value of ``NAME``.  A missing ``NAME`` is an error
  unless the caller asks for a report via :func:`resolve_with_report`.
- ``${NAME:-default}`` uses ``default`` when ``NAME`` is missing or empty.
- Self and mutual references are reported as :class:`CycleError`.
- A default ends at the first ``}``, so defaults cannot contain a literal ``}``.
- A lone ``$`` that is not followed by ``{`` is copied literally.

Layers are merged in order, and later layers override earlier ones.  Everything
is pure and deterministic: no environment is read and no I/O happens.  Only the
standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "CycleError",
    "EnvResolveError",
    "MissingKeyError",
    "ResolveResult",
    "TemplateSyntaxError",
    "merge_layers",
    "resolve_layers",
    "resolve_template",
    "resolve_with_report",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for resolution failures."""


class MissingKeyError(EnvResolveError):
    """A referenced variable is absent and has no default.

    ``key`` is the missing name and ``chain`` is the tuple of names whose
    resolution led to the reference, outermost first.
    """

    def __init__(self, key: str, chain: tuple[str, ...]) -> None:
        self.key = key
        self.chain = chain
        via = " -> ".join(chain) if chain else "<template>"
        super().__init__(f"missing environment key {key!r} (referenced via {via})")


class CycleError(EnvResolveError):
    """Resolution revisits a name that is already being resolved.

    ``cycle`` lists the names in the loop, starting and ending with the repeated name.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cyclic environment reference: " + " -> ".join(cycle))


class TemplateSyntaxError(EnvResolveError):
    """A template is malformed, for example an unterminated or invalid ``${...}``."""


@dataclass(frozen=True)
class ResolveResult:
    """Outcome of :func:`resolve_with_report`.

    ``value`` is the rendered text, with missing keys replaced by the empty string.
    ``missing`` is the sorted, de-duplicated tuple of keys that had no value and no default.
    """

    value: str
    missing: tuple[str, ...]


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[object, ...] | None


def _parse(text: str, pos: int, in_default: bool) -> tuple[tuple[object, ...], int]:
    """Parse ``text`` from ``pos`` into literal strings and :class:`_Ref` parts.

    When ``in_default`` is true, parsing stops at the closing ``}`` and returns
    its index. Otherwise it runs to the end of the text.
    """
    parts: list[object] = []
    buf: list[str] = []
    while pos < len(text):
        if text.startswith("${", pos):
            if buf:
                parts.append("".join(buf))
                buf = []
            match = _NAME_RE.match(text, pos + 2)
            if match is None:
                raise TemplateSyntaxError(f"invalid variable name at offset {pos}")
            name = match.group(0)
            cursor = match.end()
            default: tuple[object, ...] | None = None
            if text.startswith(":-", cursor):
                default, cursor = _parse(text, cursor + 2, True)
            if not text.startswith("}", cursor):
                raise TemplateSyntaxError(f"unterminated reference to {name!r} at offset {pos}")
            parts.append(_Ref(name, default))
            pos = cursor + 1
        elif in_default and text[pos] == "}":
            break
        else:
            buf.append(text[pos])
            pos += 1
    if in_default and pos >= len(text):
        raise TemplateSyntaxError("unterminated default value: missing '}'")
    if buf:
        parts.append("".join(buf))
    return tuple(parts), pos


def _render(
    parts: tuple[object, ...],
    env: Mapping[str, str],
    chain: tuple[str, ...],
    missing: set[str] | None,
) -> str:
    out: list[str] = []
    for part in parts:
        if isinstance(part, _Ref):
            out.append(_lookup(part, env, chain, missing))
        else:
            out.append(str(part))
    return "".join(out)


def _lookup(
    ref: _Ref,
    env: Mapping[str, str],
    chain: tuple[str, ...],
    missing: set[str] | None,
) -> str:
    name = ref.name
    if name in chain:
        start = chain.index(name)
        raise CycleError(chain[start:] + (name,))
    inner = chain + (name,)
    value = env.get(name, "")
    if value:
        return _render(_parse(value, 0, False)[0], env, inner, missing)
    if ref.default is not None:
        return _render(ref.default, env, inner, missing)
    if name in env:
        return ""
    if missing is None:
        raise MissingKeyError(name, chain)
    missing.add(name)
    return ""


def _check_mapping(env: object) -> None:
    if not isinstance(env, Mapping):
        raise TypeError(f"env must be a Mapping, not {type(env).__name__}")
    for key, value in env.items():
        if not isinstance(key, str) or _NAME_RE.fullmatch(key) is None:
            raise ValueError(f"invalid environment key: {key!r}")
        if not isinstance(value, str):
            raise TypeError(f"value for {key!r} must be str, not {type(value).__name__}")


def _check_template(template: object) -> None:
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")


def resolve_template(template: str, env: Mapping[str, str]) -> str:
    """Return ``template`` with every reference replaced.

    Raises :class:`MissingKeyError` for an undefined key without a default,
    :class:`CycleError` for a cyclic reference and :class:`TemplateSyntaxError`
    for a malformed template.
    """
    _check_template(template)
    _check_mapping(env)
    parts, _ = _parse(template, 0, False)
    return _render(parts, env, (), None)


def resolve_with_report(template: str, env: Mapping[str, str]) -> ResolveResult:
    """Resolve ``template`` but collect missing keys instead of raising for them.

    Missing keys without a default are replaced by ``""`` and listed in
    ``ResolveResult.missing``. Cycles and syntax errors still raise.
    """
    _check_template(template)
    _check_mapping(env)
    parts, _ = _parse(template, 0, False)
    missing: set[str] = set()
    value = _render(parts, env, (), missing)
    return ResolveResult(value=value, missing=tuple(sorted(missing)))


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Merge environment layers in order; later layers override earlier ones."""
    if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a Sequence of Mapping, not {type(layers).__name__}")
    merged: dict[str, str] = {}
    for layer in layers:
        _check_mapping(layer)
        merged.update(layer)
    return merged


def resolve_layers(template: str, layers: Sequence[Mapping[str, str]]) -> str:
    """Merge ``layers`` (later wins) and resolve ``template`` against the result."""
    return resolve_template(template, merge_layers(layers))
