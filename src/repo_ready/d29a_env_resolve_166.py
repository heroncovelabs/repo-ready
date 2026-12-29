"""Resolve layered environment variable templates with ``${VAR:-default}`` syntax.

A template is a string containing references of the form ``${NAME}`` or
``${NAME:-default}``.  The default may itself contain references.  Text outside
references is literal; a ``$`` that is not followed by ``{`` is literal too.

Lookup order for a name is the *templates* mapping first, then each layer in the
order given (highest precedence first).  The first mapping that defines the name
supplies its template, which is resolved recursively.  As in POSIX ``:-``, a
default is used when the name is undefined **or** resolves to an empty string.

Every record of every mapping is validated and parsed before any resolution, so
a malformed record is reported even when no reference reaches it.  Failures:

- ``TypeError`` when an argument has the wrong type (not a mapping, not a
  sequence of mappings, a non-``str`` key or value, a non-``int`` depth);
- :class:`EnvTemplateError` for malformed syntax or an invalid variable name;
- :class:`EnvCycleError` when a name is reached again while it is being resolved;
- :class:`EnvMissingKeyError` when an undefined name has no default;
- :class:`EnvResolveError` when the reference chain exceeds ``max_depth``.

All ``EnvResolveError`` subclasses are ``ValueError`` subclasses.  Output is
deterministic: :func:`resolve_env_templates` returns keys in sorted order and
always reports the first failing key in that order.  This module uses only the
standard library and never reads ``os.environ`` itself.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "EnvCycleError",
    "EnvMissingKeyError",
    "EnvResolveError",
    "EnvTemplateError",
    "Literal",
    "Reference",
    "Segment",
    "parse_template",
    "resolve_env_template",
    "resolve_env_templates",
]

DEFAULT_MAX_DEPTH = 64
_MAX_NESTING = 32
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Base class for resolution failures."""


class EnvTemplateError(EnvResolveError):
    """Raised for malformed template syntax, names, or records."""


class EnvCycleError(EnvResolveError):
    """Raised when a variable's template refers back to itself."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("reference cycle: " + " -> ".join(cycle))


class EnvMissingKeyError(EnvResolveError):
    """Raised when an undefined variable has no default.

    ``chain`` lists the variables being resolved when the miss happened,
    outermost first; it is empty for a reference made directly in a template.
    """

    def __init__(self, key: str, chain: tuple[str, ...]) -> None:
        self.key = key
        self.chain = chain
        via = (" (referenced via " + " -> ".join(chain) + ")") if chain else ""
        super().__init__(f"missing environment variable {key!r}{via}")


@dataclass(frozen=True)
class Literal:
    """Literal text inside a template."""

    text: str


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when no ``:-`` clause was written.
    """

    name: str
    default: tuple[Segment, ...] | None


Segment = Literal | Reference


def _check_str(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    return value


def _check_mapping(value: object, what: str) -> Mapping[object, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{what} must be a Mapping, not {type(value).__name__}")
    return value


def _check_name(name: str) -> str:
    if _NAME_RE.fullmatch(name) is None:
        raise EnvTemplateError(f"invalid variable name {name!r}")
    return name


def _parse(text: str, pos: int, in_default: bool, depth: int) -> tuple[list[Segment], int]:
    if depth > _MAX_NESTING:
        raise EnvTemplateError(f"references nested deeper than {_MAX_NESTING}")
    segments: list[Segment] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            segments.append(Literal("".join(buf)))
            buf.clear()

    while pos < len(text):
        char = text[pos]
        if char == "}" and in_default:
            flush()
            return segments, pos
        if char != "$" or text[pos + 1 : pos + 2] != "{":
            buf.append(char)
            pos += 1
            continue
        flush()
        match = _NAME_RE.match(text, pos + 2)
        if match is None:
            raise EnvTemplateError(f"expected variable name after '${{' at offset {pos}")
        name = match.group(0)
        pos = match.end()
        if text[pos : pos + 1] == "}":
            segments.append(Reference(name, None))
            pos += 1
        elif text[pos : pos + 2] == ":-":
            default, pos = _parse(text, pos + 2, True, depth + 1)
            if text[pos : pos + 1] != "}":
                raise EnvTemplateError(f"unclosed reference to {name!r}")
            segments.append(Reference(name, tuple(default)))
            pos += 1
        else:
            raise EnvTemplateError(f"malformed reference to {name!r} at offset {pos}")
    if in_default:
        raise EnvTemplateError("unclosed default value in reference")
    flush()
    return segments, pos


def parse_template(template: str) -> tuple[Segment, ...]:
    """Parse ``template`` into literal and reference segments.

    Raises ``TypeError`` for a non-``str`` argument and :class:`EnvTemplateError`
    for malformed syntax.
    """
    _check_str(template, "template")
    segments, _ = _parse(template, 0, False, 0)
    return tuple(segments)


class _Resolver:
    def __init__(self, mappings: list[dict[str, tuple[Segment, ...]]], max_depth: int) -> None:
        self._mappings = mappings
        self._max_depth = max_depth
        self._memo: dict[str, str] = {}

    def _lookup_template(self, name: str) -> tuple[Segment, ...] | None:
        for mapping in self._mappings:
            if name in mapping:
                return mapping[name]
        return None

    def _name_value(self, name: str, chain: tuple[str, ...]) -> str | None:
        """Resolve ``name`` through the mappings; ``None`` when undefined everywhere."""
        if name in chain:
            start = chain.index(name)
            raise EnvCycleError(chain[start:] + (name,))
        if name in self._memo:
            return self._memo[name]
        template = self._lookup_template(name)
        if template is None:
            return None
        if len(chain) + 1 > self._max_depth:
            raise EnvResolveError(f"reference chain deeper than {self._max_depth} at {name!r}")
        value = self._render(template, chain + (name,))
        self._memo[name] = value
        return value

    def _render(self, segments: tuple[Segment, ...], chain: tuple[str, ...]) -> str:
        parts: list[str] = []
        for segment in segments:
            if isinstance(segment, Literal):
                parts.append(segment.text)
                continue
            value = self._name_value(segment.name, chain)
            if value is None or value == "":
                if segment.default is None:
                    raise EnvMissingKeyError(segment.name, chain)
                value = self._render(segment.default, chain)
            parts.append(value)
        return "".join(parts)


def _validate_max_depth(max_depth: object) -> int:
    if type(max_depth) is not int:
        raise TypeError(f"max_depth must be int, not {type(max_depth).__name__}")
    if max_depth < 1:
        raise EnvResolveError(f"max_depth must be at least 1, not {max_depth}")
    return max_depth


def _validate_layers(layers: object) -> list[Mapping[object, object]]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, not {type(layers).__name__}")
    return [_check_mapping(layer, f"layers[{i}]") for i, layer in enumerate(layers)]


def _compile_mapping(mapping: Mapping[object, object], what: str) -> dict[str, tuple[Segment, ...]]:
    compiled: dict[str, tuple[Segment, ...]] = {}
    for key in sorted(mapping, key=lambda k: repr(k)):
        name = _check_name(_check_str(key, f"{what} key"))
        value = _check_str(mapping[key], f"{what}[{name!r}] value")
        compiled[name] = parse_template(value)
    return compiled


def _build(
    first: Mapping[object, object] | None,
    env: Mapping[object, object] | None,
    layers: object,
    max_depth: object,
) -> tuple[list[dict[str, tuple[Segment, ...]]], int]:
    """Validate and compile every mapping; ``first`` (templates) is optional."""
    depth = _validate_max_depth(max_depth)
    layer_list = _validate_layers(layers)
    mappings: list[dict[str, tuple[Segment, ...]]] = []
    if first is not None:
        mappings.append(_compile_mapping(first, "templates"))
    if env is not None:
        mappings.append(_compile_mapping(_check_mapping(env, "env"), "env"))
    for i, layer in enumerate(layer_list):
        mappings.append(_compile_mapping(layer, f"layers[{i}]"))
    return mappings, depth


def resolve_env_template(
    template: str,
    env: Mapping[str, str],
    *,
    layers: Sequence[Mapping[str, str]] = (),
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> str:
    """Resolve one ``template`` against ``env`` followed by ``layers``.

    ``env`` has the highest precedence, then ``layers`` in order.  All records
    are validated first.  See the module docstring for the error types.
    """
    _check_str(template, "template")
    mappings, depth = _build(None, _check_mapping(env, "env"), layers, max_depth)
    resolver = _Resolver(mappings, depth)
    return resolver._render(parse_template(template), ())


def resolve_env_templates(
    templates: Mapping[str, str],
    *,
    layers: Sequence[Mapping[str, str]] = (),
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> dict[str, str]:
    """Resolve every entry of ``templates`` and return ``{name: value}``.

    Entries may reference each other and names in ``layers``.  Keys of the
    result are sorted.  Failures are reported for the first failing name in
    sorted order.  ``templates`` is also the highest-precedence lookup source.
    """
    mappings, depth = _build(_check_mapping(templates, "templates"), None, layers, max_depth)
    resolver = _Resolver(mappings, depth)
    result: dict[str, str] = {}
    for name in sorted(mappings[0]):
        value = resolver._name_value(name, ())
        if value is None:  # unreachable: the name is defined in mappings[0]
            raise EnvResolveError(f"internal error resolving {name!r}")
        result[name] = value
    return result
