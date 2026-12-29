"""Resolve layered environment variable templates such as ``${VAR:-default}``.

Syntax (only these forms are recognised; any other ``$`` is literal text):

- ``${NAME}`` is replaced by the value of ``NAME``; ``NAME`` must be set.
- ``${NAME:-default}`` is replaced by ``NAME`` when it is set and non-empty,
  otherwise by ``default``.  ``default`` may itself contain references.
- ``NAME`` matches ``[A-Za-z_][A-Za-z0-9_]*``.

Environment values may themselves be templates, so a value can reference other
variables ("layered" resolution).  Cycles between variables are detected and
reported with the full chain; every missing variable without a default is
reported at once, sorted by name.

Public API: :func:`resolve_template`, :func:`resolve_layers`,
:func:`merge_layers`, :class:`ResolvedEnv` and the ``EnvResolveError`` family.
The module is pure: it uses only the standard library and never reads or
writes the process environment.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

__all__ = [
    "EnvCycleError",
    "EnvResolveError",
    "EnvTemplateError",
    "MissingEnvKeyError",
    "ResolvedEnv",
    "merge_layers",
    "resolve_layers",
    "resolve_template",
]

DEFAULT_MAX_DEPTH = 32
_MAX_DEPTH_LIMIT = 256
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for every resolution failure caused by the input values."""


class EnvTemplateError(EnvResolveError):
    """A template (or an environment value used as a template) is malformed."""


class EnvCycleError(EnvResolveError):
    """Variables reference each other in a loop.

    ``cycle`` holds the names along the loop, starting and ending with the
    variable that closes it, e.g. ``("A", "B", "A")``.
    """

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("environment variable cycle: " + " -> ".join(cycle))


class MissingEnvKeyError(EnvResolveError):
    """One or more referenced variables are unset and have no default.

    ``names`` holds every missing name, sorted and de-duplicated.
    """

    def __init__(self, names: tuple[str, ...]) -> None:
        self.names = names
        super().__init__("missing environment variables without default: " + ", ".join(names))


@dataclass(frozen=True)
class ResolvedEnv:
    """Result of a successful resolution.

    ``value`` is the resolved text.  ``used`` lists the variables whose set,
    non-empty value was read; ``defaulted`` lists the variables that fell back
    to a default.  Both are sorted and de-duplicated.
    """

    value: str
    used: tuple[str, ...] = field(default=())
    defaulted: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[object, ...] | None


def _check_max_depth(max_depth: object) -> int:
    if type(max_depth) is not int:
        raise TypeError(f"max_depth must be int, not {type(max_depth).__name__}")
    if not 1 <= max_depth <= _MAX_DEPTH_LIMIT:
        raise ValueError(f"max_depth must be between 1 and {_MAX_DEPTH_LIMIT}")
    return max_depth


def _check_name(name: object, what: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"{what} must be str, not {type(name).__name__}")
    if _NAME_RE.fullmatch(name) is None:
        raise EnvResolveError(f"{what} {name!r} is not a valid variable name")
    return name


def _check_env(env: object) -> dict[str, str]:
    if not isinstance(env, Mapping):
        raise TypeError(f"env must be a Mapping, not {type(env).__name__}")
    checked: dict[str, str] = {}
    for key, value in env.items():
        _check_name(key, "environment key")
        if not isinstance(value, str):
            raise TypeError(
                f"value for {key!r} must be str, not {type(value).__name__}"
            )
        checked[key] = value
    return checked


def _parse(text: str, max_depth: int, source: str | None) -> tuple[object, ...]:
    """Parse ``text`` into literal ``str`` pieces and :class:`_Ref` nodes."""

    where = f" in {source!r}" if source is not None else ""

    def parse_seq(i: int, nest: int, in_default: bool) -> tuple[tuple[object, ...], int]:
        out: list[object] = []
        buf: list[str] = []
        while i < len(text):
            ch = text[i]
            if ch == "}" and in_default:
                break
            if ch == "$" and text.startswith("{", i + 1):
                if buf:
                    out.append("".join(buf))
                    buf = []
                ref, i = parse_ref(i + 2, nest)
                out.append(ref)
            else:
                buf.append(ch)
                i += 1
        if buf:
            out.append("".join(buf))
        return tuple(out), i

    def parse_ref(i: int, nest: int) -> tuple[_Ref, int]:
        if nest >= max_depth:
            raise EnvTemplateError(f"nesting deeper than {max_depth}{where}")
        match = _NAME_RE.match(text, i)
        if match is None:
            raise EnvTemplateError(f"missing or invalid variable name at offset {i}{where}")
        name = match.group()
        j = match.end()
        if text.startswith("}", j):
            return _Ref(name, None), j + 1
        if text.startswith(":-", j):
            default, k = parse_seq(j + 2, nest + 1, True)
            if k >= len(text):
                raise EnvTemplateError(f"unterminated reference to {name!r}{where}")
            return _Ref(name, default), k + 1
        if j >= len(text):
            raise EnvTemplateError(f"unterminated reference to {name!r}{where}")
        raise EnvTemplateError(
            f"unexpected character {text[j]!r} at offset {j}; expected '}}' or ':-'{where}"
        )

    segments, end = parse_seq(0, 0, False)
    if end != len(text):  # pragma: no cover - top level never stops early
        raise EnvTemplateError(f"unexpected '}}' at offset {end}{where}")
    return segments


class _Resolver:
    def __init__(self, env: dict[str, str], max_depth: int) -> None:
        self._env = env
        self._max_depth = max_depth
        self._memo: dict[str, str] = {}
        self._parsed: dict[str, tuple[object, ...]] = {
            name: _parse(value, max_depth, name) for name, value in env.items()
        }
        self._missing: set[str] = set()
        self._used: set[str] = set()
        self._defaulted: set[str] = set()

    def render(self, segments: tuple[object, ...], stack: tuple[str, ...]) -> str:
        parts: list[str] = []
        for seg in segments:
            if isinstance(seg, _Ref):
                parts.append(self._ref(seg, stack))
            else:
                parts.append(str(seg))
        return "".join(parts)

    def _ref(self, ref: _Ref, stack: tuple[str, ...]) -> str:
        name = ref.name
        if name in stack:
            start = stack.index(name)
            raise EnvCycleError(stack[start:] + (name,))
        if len(stack) >= self._max_depth:
            raise EnvResolveError(f"resolution deeper than {self._max_depth} at {name!r}")
        value = self._env.get(name)
        if ref.default is not None and not value:
            self._defaulted.add(name)
            return self.render(ref.default, stack + (name,))
        if value is None:
            self._missing.add(name)
            return ""
        self._used.add(name)
        return self._expand(name, stack + (name,))

    def _expand(self, name: str, stack: tuple[str, ...]) -> str:
        if name not in self._memo:
            self._memo[name] = self.render(self._parsed[name], stack)
        return self._memo[name]

    def finish(self, value: str) -> ResolvedEnv:
        if self._missing:
            raise MissingEnvKeyError(tuple(sorted(self._missing)))
        return ResolvedEnv(
            value=value,
            used=tuple(sorted(self._used)),
            defaulted=tuple(sorted(self._defaulted)),
        )


def resolve_template(
    template: str,
    env: Mapping[str, str],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> ResolvedEnv:
    """Resolve ``template`` against ``env``.

    Every entry of ``env`` is validated (names must be valid identifiers and
    values must be ``str``) and parsed, even if it is never referenced.
    Values of ``env`` may themselves contain references.  ``max_depth`` bounds
    reference nesting in templates and chained lookups.

    Raises ``TypeError`` for wrong argument types, :class:`EnvTemplateError`
    for malformed syntax, :class:`EnvCycleError` for loops,
    :class:`MissingEnvKeyError` for unset variables without defaults and
    :class:`EnvResolveError` for other invalid input.
    """

    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    depth = _check_max_depth(max_depth)
    checked = _check_env(env)
    resolver = _Resolver(checked, depth)
    segments = _parse(template, depth, None)
    value = resolver.render(segments, ())
    return resolver.finish(value)


def _check_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, not {type(layers).__name__}")
    checked = tuple(layers)
    for index, layer in enumerate(checked):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layers[{index}] must be a Mapping, not {type(layer).__name__}")
    return checked


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Merge ``layers`` into one mapping; later layers override earlier ones.

    Every entry of every layer is validated.  An empty sequence yields ``{}``.
    """

    merged: dict[str, str] = {}
    for layer in _check_layers(layers):
        merged.update(_check_env(layer))
    return merged


def resolve_layers(
    template: str,
    layers: Sequence[Mapping[str, str]],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> ResolvedEnv:
    """Merge ``layers`` (later wins) and resolve ``template`` against the result."""

    return resolve_template(template, merge_layers(layers), max_depth=max_depth)
