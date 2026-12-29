"""Resolve layered ``${VAR:-default}`` environment variable templates.

A template is a plain string in which ``${NAME}`` and ``${NAME:-default}``
are references. A bare ``$`` that is not followed by ``{`` is literal text.

Lookup order for a reference ``NAME``:

1. ``environ[NAME]`` when it is set and non-empty (highest layer);
2. ``templates[NAME]``, expanded recursively (the template layer);
3. the ``:-`` default, when one was written;
4. otherwise :class:`MissingKeyError` is raised.

A value that resolves to the empty string falls through to the default,
matching shell ``:-`` semantics. Defaults are literal text: they may not
contain ``{`` or ``}`` and are not expanded further.

Everything is stdlib-only and deterministic. Inputs are validated strictly:
wrong types raise :class:`TypeError`, invalid names and malformed references
raise :class:`ValueError` subclasses. Cycles raise :class:`CycleError`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "CycleError",
    "EnvResolveError",
    "MalformedTemplateError",
    "MissingKeyError",
    "Part",
    "Reference",
    "find_references",
    "parse_template",
    "resolve_env",
    "resolve_template",
]

_NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
_NAME_RE = re.compile(_NAME_PATTERN)
_REF_RE = re.compile(rf"({_NAME_PATTERN})(?::-([^{{}}]*))?")
_OPEN = "${"


class EnvResolveError(ValueError):
    """Base class for every resolution failure raised by this module."""


class MalformedTemplateError(EnvResolveError):
    """A ``${`` reference is unterminated or syntactically invalid."""


class MissingKeyError(EnvResolveError):
    """A reference has no value, no template and no default.

    ``key`` is the missing name and ``chain`` is the tuple of template names
    that were being expanded when the lookup failed (outermost first).
    """

    def __init__(self, key: str, chain: tuple[str, ...] = ()) -> None:
        self.key = key
        self.chain = chain
        via = f" (referenced via {' -> '.join(chain)})" if chain else ""
        super().__init__(f"missing environment key {key!r}{via}")


class CycleError(EnvResolveError):
    """Template expansion revisits a name that is already being expanded.

    ``cycle`` lists the names around the loop, starting and ending with the
    repeated name, for example ``("A", "B", "A")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__(f"cycle detected: {' -> '.join(cycle)}")


@dataclass(frozen=True)
class Reference:
    """A parsed ``${NAME}`` or ``${NAME:-default}`` reference."""

    name: str
    default: str | None = None


Part = str | Reference


def _check_text(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be str, got {type(value).__name__}")
    return value


def _check_layer(layer: object, label: str) -> dict[str, str]:
    """Validate a name -> value mapping and return a plain dict copy."""
    if layer is None:
        return {}
    if not isinstance(layer, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(layer).__name__}")
    out: dict[str, str] = {}
    for key, value in layer.items():
        if not isinstance(key, str):
            raise TypeError(f"{label} keys must be str, got {type(key).__name__}")
        if _NAME_RE.fullmatch(key) is None:
            raise ValueError(f"invalid name in {label}: {key!r}")
        if not isinstance(value, str):
            raise TypeError(
                f"{label}[{key!r}] must be str, got {type(value).__name__}"
            )
        out[key] = value
    return out


def parse_template(template: str) -> tuple[Part, ...]:
    """Split ``template`` into literal ``str`` parts and :class:`Reference` parts.

    Raises :class:`MalformedTemplateError` for an unterminated ``${`` or for a
    reference whose body is not ``NAME`` or ``NAME:-default``.
    """
    _check_text(template, "template")
    parts: list[Part] = []
    pos = 0
    while True:
        start = template.find(_OPEN, pos)
        if start == -1:
            if pos < len(template):
                parts.append(template[pos:])
            return tuple(parts)
        if start > pos:
            parts.append(template[pos:start])
        end = template.find("}", start + len(_OPEN))
        if end == -1:
            raise MalformedTemplateError(
                f"unterminated reference at offset {start} in {template!r}"
            )
        match = _REF_RE.fullmatch(template, start + len(_OPEN), end)
        if match is None:
            raise MalformedTemplateError(
                f"malformed reference {template[start:end + 1]!r}"
            )
        parts.append(Reference(match.group(1), match.group(2)))
        pos = end + 1


def find_references(template: str) -> tuple[str, ...]:
    """Return the sorted, de-duplicated names referenced by ``template``."""
    names = {part.name for part in parse_template(template) if isinstance(part, Reference)}
    return tuple(sorted(names))


def _resolve_text(
    template: str,
    templates: dict[str, str],
    environ: dict[str, str],
    chain: tuple[str, ...],
) -> str:
    pieces: list[str] = []
    for part in parse_template(template):
        if isinstance(part, str):
            pieces.append(part)
        else:
            pieces.append(_resolve_ref(part, templates, environ, chain))
    return "".join(pieces)


def _resolve_ref(
    ref: Reference,
    templates: dict[str, str],
    environ: dict[str, str],
    chain: tuple[str, ...],
) -> str:
    value = environ.get(ref.name, "")
    if value:
        return value
    if ref.name in templates:
        if ref.name in chain:
            raise CycleError(chain[chain.index(ref.name):] + (ref.name,))
        resolved = _resolve_text(
            templates[ref.name], templates, environ, chain + (ref.name,)
        )
        if resolved or ref.default is None:
            return resolved
    if ref.default is not None:
        return ref.default
    raise MissingKeyError(ref.name, chain)


def resolve_template(
    template: str,
    templates: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Resolve a single ``template`` against the template and environ layers."""
    _check_text(template, "template")
    return _resolve_text(
        template, _check_layer(templates, "templates"), _check_layer(environ, "environ"), ()
    )


def resolve_env(
    templates: Mapping[str, str] | None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Resolve every key of ``templates`` and return a dict sorted by key.

    Each key is looked up with the same layering as :func:`resolve_template`,
    so ``environ`` overrides the template of the same name. Cycles and missing
    keys raise the errors described in the module docstring.
    """
    layer = _check_layer(templates, "templates")
    env = _check_layer(environ, "environ")
    resolved: dict[str, str] = {}
    for key in sorted(layer):
        resolved[key] = _resolve_ref(Reference(key), layer, env, ())
    return resolved
