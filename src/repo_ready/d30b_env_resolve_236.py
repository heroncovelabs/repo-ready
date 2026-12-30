"""Resolve layered environment variable templates.

``resolve_env`` expands ``${NAME}`` and ``${NAME:-default}`` references found in
the values of a template mapping.  Optional ``overrides`` take precedence over
template entries with the same name, so callers can layer a process
environment on top of defaults.

Lookup rules for a reference ``${NAME}`` or ``${NAME:-default}``:

- when ``NAME`` is defined in the effective layer (overrides first, then the
  template) its own value is resolved and used;
- otherwise the ``:-default`` is used (the default may itself contain
  references); a bare ``${NAME}`` raises :class:`MissingKeyError`.

A reference that leads back to a key already being resolved raises
:class:`CyclicReferenceError`.  Malformed references (bad names, unterminated
braces, ``${NAME:X}``) raise :class:`MalformedTemplateError`.  ``$`` not followed
by ``{`` is literal text.

The module only uses the standard library and never reads ``os.environ``;
callers pass the mappings explicitly.  Output is a plain ``dict`` ordered by
key so results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

__all__ = [
    "CyclicReferenceError",
    "EnvResolveError",
    "MalformedTemplateError",
    "MissingKeyError",
    "resolve_env",
]

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_VALID_NAME_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")


class EnvResolveError(ValueError):
    """Base class for every error raised by :func:`resolve_env`."""


class MissingKeyError(EnvResolveError):
    """A bare ``${NAME}`` reference names a key that is not defined.

    ``key`` is the missing name and ``referenced_by`` the template key whose
    value contains the reference.
    """

    def __init__(self, key: str, referenced_by: str) -> None:
        self.key = key
        self.referenced_by = referenced_by
        super().__init__(
            f"{key!r} is referenced by {referenced_by!r} but is not defined "
            "and has no default"
        )


class CyclicReferenceError(EnvResolveError):
    """References form a cycle.  ``cycle`` lists the keys, first == last."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cyclic environment reference: " + " -> ".join(cycle))


class MalformedTemplateError(EnvResolveError):
    """A reference is syntactically invalid.  ``key`` is the template key."""

    def __init__(self, key: str, detail: str) -> None:
        self.key = key
        super().__init__(f"malformed reference in {key!r}: {detail}")


def _validate_mapping(data: object, label: str) -> dict[str, str]:
    if not isinstance(data, Mapping):
        raise TypeError(f"{label} must be a mapping, not {type(data).__name__}")
    checked: dict[str, str] = {}
    for key, value in data.items():
        if not isinstance(key, str):
            raise TypeError(f"{label} keys must be str, not {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(
                f"{label} value for {key!r} must be str, not {type(value).__name__}"
            )
        if _VALID_NAME_RE.match(key) is None:
            raise MalformedTemplateError(key, "key is not a valid variable name")
        checked[key] = value
    return checked


def _expand(
    text: str,
    owner: str,
    stack: tuple[str, ...],
    scope: Mapping[str, str],
    cache: dict[str, str],
) -> str:
    out: list[str] = []
    i = 0
    length = len(text)
    while i < length:
        if not text.startswith("${", i):
            out.append(text[i])
            i += 1
            continue
        name_match = _NAME_RE.match(text, i + 2)
        if name_match is None:
            raise MalformedTemplateError(owner, "expected a variable name after '${'")
        name = name_match.group(0)
        j = name_match.end()
        default: str | None
        if text.startswith("}", j):
            default = None
            j += 1
        elif text.startswith(":-", j):
            depth = 0
            k = j + 2
            while True:
                if k >= length:
                    raise MalformedTemplateError(owner, f"unterminated '${{{name}'")
                if text.startswith("${", k):
                    depth += 1
                    k += 2
                elif text[k] == "}":
                    if depth == 0:
                        break
                    depth -= 1
                    k += 1
                else:
                    k += 1
            default = text[j + 2 : k]
            j = k + 1
        else:
            raise MalformedTemplateError(
                owner, f"expected '}}' or ':-' after {name!r}"
            )
        out.append(_lookup(name, default, owner, stack, scope, cache))
        i = j
    return "".join(out)


def _lookup(
    name: str,
    default: str | None,
    owner: str,
    stack: tuple[str, ...],
    scope: Mapping[str, str],
    cache: dict[str, str],
) -> str:
    if name in scope:
        return _resolve_key(name, stack, scope, cache)
    if default is not None:
        return _expand(default, owner, stack, scope, cache)
    raise MissingKeyError(name, owner)


def _resolve_key(
    name: str,
    stack: tuple[str, ...],
    scope: Mapping[str, str],
    cache: dict[str, str],
) -> str:
    if name in cache:
        return cache[name]
    if name in stack:
        start = stack.index(name)
        raise CyclicReferenceError(stack[start:] + (name,))
    value = _expand(scope[name], name, stack + (name,), scope, cache)
    cache[name] = value
    return value


def resolve_env(
    template: Mapping[str, str],
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return ``template`` with every ``${...}`` reference expanded.

    ``overrides`` entries replace template entries of the same name before
    resolution.  The result has one entry per effective key, sorted by key.

    Raises ``TypeError`` for non-mapping arguments or non-``str`` keys/values,
    :class:`MalformedTemplateError` for invalid names or references,
    :class:`MissingKeyError` for undefined references without a default and
    :class:`CyclicReferenceError` for circular references.
    """
    base = _validate_mapping(template, "template")
    layer = _validate_mapping(overrides if overrides is not None else {}, "overrides")
    scope: dict[str, str] = {**base, **layer}
    cache: dict[str, str] = {}
    return {name: _resolve_key(name, (), scope, cache) for name in sorted(scope)}
