"""Resolve layered environment variable templates of the form ``${VAR:-default}``.

Stdlib-only utility (variant d29a-056).

Syntax
------
* ``${NAME}`` is replaced by the value of ``NAME``; it is *missing* when
  ``NAME`` is not in the environment.
* ``${NAME:-default}`` uses ``default`` when ``NAME`` is unset **or empty**.
  The default may itself contain placeholders (nested to a bounded depth).
* Any other ``$`` is literal text. A ``${`` that does not form a valid
  placeholder, or is never closed, is a syntax error.

Layering
--------
Environment values are templates too: ``A=${B}`` and ``B=x`` resolve ``A`` to
``x``. Reference chains are bounded by ``max_depth``; a reference back to a
variable that is still being resolved raises :class:`EnvCycleError`.

Every entry of the environment mapping is validated (key, value type and
template syntax) even when the template does not reference it, so malformed
input is reported deterministically rather than depending on the template.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "EnvCycleError",
    "EnvMissingVariableError",
    "EnvResolution",
    "EnvResolveError",
    "EnvTemplateSyntaxError",
    "resolve_env_template",
]

DEFAULT_MAX_DEPTH = 32
"""Default bound on nested references (env-value chains plus default nesting)."""

_MAX_PARSE_NESTING = 32
_NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
_NAME_RE = re.compile(_NAME_PATTERN)
_KEY_RE = re.compile(_NAME_PATTERN)


class EnvResolveError(ValueError):
    """Base class for environment template resolution failures."""


class EnvTemplateSyntaxError(EnvResolveError):
    """A template (or environment value) contains a malformed placeholder."""

    def __init__(self, reason: str, position: int, source: str) -> None:
        self.reason = reason
        self.position = position
        self.source = source
        super().__init__(f"{reason} at position {position} in {source}")


class EnvCycleError(EnvResolveError):
    """A variable references itself, directly or through other variables."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cyclic environment reference: " + " -> ".join(cycle))


class EnvMissingVariableError(EnvResolveError):
    """Strict resolution found placeholders without a value or default."""

    def __init__(self, names: tuple[str, ...]) -> None:
        self.names = names
        super().__init__("missing environment variables: " + ", ".join(names))


@dataclass(frozen=True)
class EnvResolution:
    """Result of a template resolution.

    ``missing`` is the sorted, de-duplicated tuple of variable names that were
    referenced without a value or default. It is only non-empty when resolution
    ran in non-strict mode; in that case the placeholder text is kept verbatim.
    """

    value: str
    missing: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.value, str):
            raise TypeError(f"value must be str, not {type(self.value).__name__}")
        if not isinstance(self.missing, tuple):
            raise TypeError(f"missing must be tuple, not {type(self.missing).__name__}")
        for name in self.missing:
            if not isinstance(name, str):
                raise TypeError(f"missing entries must be str, not {type(name).__name__}")


@dataclass(frozen=True)
class _Literal:
    text: str


@dataclass(frozen=True)
class _Placeholder:
    name: str
    default: tuple[_Segment, ...] | None
    raw: str


_Segment = Union[_Literal, _Placeholder]


def _parse(text: str, pos: int, nested: bool, depth: int, source: str) -> tuple[list[_Segment], int]:
    """Parse ``text`` from ``pos``.

    When ``nested`` is true, parsing stops at the first unescaped ``}`` (which is
    left for the caller to consume); otherwise the whole string is parsed.
    """
    segments: list[_Segment] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            segments.append(_Literal("".join(buf)))
            buf.clear()

    while pos < len(text):
        if text.startswith("${", pos):
            start = pos
            match = _NAME_RE.match(text, pos + 2)
            if match is None:
                raise EnvTemplateSyntaxError("expected variable name after '${'", start, source)
            name = match.group(0)
            after_name = match.end()
            default: tuple[_Segment, ...] | None
            if text.startswith("}", after_name):
                default = None
                pos = after_name + 1
            elif text.startswith(":-", after_name):
                if depth >= _MAX_PARSE_NESTING:
                    raise EnvTemplateSyntaxError("placeholder nesting too deep", start, source)
                parsed, end = _parse(text, after_name + 2, True, depth + 1, source)
                if end >= len(text):
                    raise EnvTemplateSyntaxError(f"unterminated placeholder for {name!r}", start, source)
                default = tuple(parsed)
                pos = end + 1
            else:
                raise EnvTemplateSyntaxError(f"invalid placeholder for {name!r}", start, source)
            flush()
            segments.append(_Placeholder(name, default, text[start:pos]))
        elif nested and text[pos] == "}":
            break
        else:
            buf.append(text[pos])
            pos += 1
    flush()
    return segments, pos


class _Resolver:
    def __init__(self, env_segments: Mapping[str, tuple[_Segment, ...]], max_depth: int) -> None:
        self._env = env_segments
        self._max_depth = max_depth
        self._cache: dict[str, str] = {}
        self.missing: set[str] = set()

    def render(self, segments: tuple[_Segment, ...] | list[_Segment], stack: tuple[str, ...]) -> str:
        parts: list[str] = []
        for segment in segments:
            if isinstance(segment, _Literal):
                parts.append(segment.text)
            else:
                parts.append(self._placeholder(segment, stack))
        return "".join(parts)

    def _push(self, name: str, stack: tuple[str, ...]) -> tuple[str, ...]:
        if len(stack) >= self._max_depth:
            raise EnvResolveError(f"reference depth exceeds {self._max_depth} while resolving {name!r}")
        return stack + (name,)

    def _placeholder(self, placeholder: _Placeholder, stack: tuple[str, ...]) -> str:
        name = placeholder.name
        if name in stack:
            cycle = stack[stack.index(name):] + (name,)
            raise EnvCycleError(cycle)
        has_default = placeholder.default is not None
        if name in self._env and (self._env[name] or not has_default):
            return self._env_value(name, stack)
        if has_default:
            return self.render(placeholder.default, self._push(name, stack))
        self.missing.add(name)
        return placeholder.raw

    def _env_value(self, name: str, stack: tuple[str, ...]) -> str:
        if name in self._cache:
            return self._cache[name]
        value = self._env[name]
        if not value:
            # An empty value counts as unset for ``${NAME:-default}``; without a
            # default it resolves to the empty string, which is not an error.
            resolved = ""
        else:
            resolved = self.render(value, self._push(name, stack))
        self._cache[name] = resolved
        return resolved


def resolve_env_template(
    template: str,
    env: Mapping[str, str],
    *,
    strict: bool = True,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> EnvResolution:
    """Resolve ``${VAR}`` / ``${VAR:-default}`` placeholders in ``template``.

    Args:
        template: The template text.
        env: Mapping of variable names to string values. Every entry is
            validated; values may themselves contain templates.
        strict: When true (default), referencing a variable that is neither set
            nor given a default raises :class:`EnvMissingVariableError` listing
            all such names. When false, the placeholder text is kept and the
            names are reported in ``EnvResolution.missing``.
        max_depth: Maximum number of nested references (env-value chains and
            default nesting). Must be at least 1.

    Raises:
        TypeError: wrong type for an argument, a non-str key or value in
            ``env``.
        ValueError: an ``env`` key that is not a valid variable name, or a
            ``max_depth`` below 1.
        EnvTemplateSyntaxError: malformed placeholder in the template or in an
            environment value.
        EnvCycleError: a variable references itself.
        EnvMissingVariableError: strict mode and a missing variable.
        EnvResolveError: the reference depth exceeds ``max_depth``.
    """
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    if not isinstance(env, Mapping):
        raise TypeError(f"env must be a Mapping, not {type(env).__name__}")
    if not isinstance(strict, bool):
        raise TypeError(f"strict must be bool, not {type(strict).__name__}")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError(f"max_depth must be int, not {type(max_depth).__name__}")
    if max_depth < 1:
        raise ValueError(f"max_depth must be at least 1, got {max_depth}")

    env_segments: dict[str, tuple[_Segment, ...]] = {}
    for key, value in env.items():
        if not isinstance(key, str):
            raise TypeError(f"env keys must be str, not {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"value for env key {key!r} must be str, not {type(value).__name__}")
        if _KEY_RE.fullmatch(key) is None:
            raise ValueError(f"invalid environment variable name {key!r}")
        parsed, _ = _parse(value, 0, False, 0, f"value of {key!r}")
        env_segments[key] = tuple(parsed)

    segments, _ = _parse(template, 0, False, 0, "template")
    resolver = _Resolver(env_segments, max_depth)
    value = resolver.render(segments, ())
    missing = tuple(sorted(resolver.missing))
    if strict and missing:
        raise EnvMissingVariableError(missing)
    return EnvResolution(value=value, missing=missing)
