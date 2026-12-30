"""Resolve layered environment variable templates.

A template is a string containing references of the forms ``${NAME}`` and
``${NAME:-DEFAULT}``. ``DEFAULT`` may itself contain references. Anything else
(including a ``$`` not followed by ``{``) is literal text.

Layers:

- the *templates* mapping (``name -> template text``) is the layer being
  resolved; a reference to a name defined there is expanded recursively;
- the *environ* mapping is the base layer; a reference to a name found only
  there is replaced by its value verbatim (it is not expanded);
- a reference found in neither layer uses its ``:-`` default when present and
  otherwise is a missing key.

Defaults are evaluated lazily, only when the reference is not found. Cycles
are detected statically over every template (including references inside
unused defaults), so resolution always terminates.

Public API:

- ``parse_template(text) -> Template`` parses one template string;
- ``resolve_env_templates(templates, environ=None) -> ResolvedEnv`` resolves
  every template, raising ``EnvMissingKeyError`` for an undefined key without
  default and ``EnvCycleError`` for cyclic references;
- ``missing_keys(templates, environ=None) -> tuple[str, ...]`` reports every
  undefined key (sorted, unique) instead of raising for it.

Wrong argument types raise ``TypeError``; invalid names, malformed templates,
cycles and missing keys raise subclasses of ``EnvResolveError`` (a
``ValueError``). Results are sorted by name, so output is deterministic.
Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Generator, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_NESTING",
    "Literal",
    "Reference",
    "Template",
    "ResolvedEnv",
    "EnvResolveError",
    "EnvSyntaxError",
    "EnvCycleError",
    "EnvMissingKeyError",
    "parse_template",
    "resolve_env_templates",
    "missing_keys",
]

NAME_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
_NAME_FULL = re.compile(NAME_PATTERN)
_NAME_PREFIX = re.compile(NAME_PATTERN)

# Maximum depth of defaults nested inside defaults (``${A:-${B:-...}}``).
MAX_NESTING = 32


class EnvResolveError(ValueError):
    """Base class for invalid names, templates, cycles and missing keys."""


class EnvSyntaxError(EnvResolveError):
    """A template is malformed; ``position`` is the offending character index."""

    def __init__(self, message: str, position: int) -> None:
        super().__init__(f"{message} at position {position}")
        self.position = position


class EnvCycleError(EnvResolveError):
    """Templates reference each other cyclically; ``cycle`` starts and ends alike."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        self.cycle = cycle
        super().__init__("cyclic environment template references: " + " -> ".join(cycle))


class EnvMissingKeyError(EnvResolveError):
    """A reference has no value and no default; ``chain`` lists the templates leading to it."""

    def __init__(self, name: str, chain: tuple[str, ...]) -> None:
        self.name = name
        self.chain = chain
        via = " (referenced from " + " -> ".join(chain) + ")" if chain else ""
        super().__init__(f"environment key {name!r} is not defined{via}")


def _require_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    return value


def _require_name(value: object, what: str) -> str:
    text = _require_str(value, what)
    if _NAME_FULL.fullmatch(text) is None:
        raise EnvResolveError(f"{what} {text!r} is not a valid variable name")
    return text


@dataclass(frozen=True)
class Literal:
    """Literal text inside a template."""

    text: str

    def __post_init__(self) -> None:
        _require_str(self.text, "Literal.text")


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference; ``default`` is None when absent."""

    name: str
    default: tuple[Segment, ...] | None = None

    def __post_init__(self) -> None:
        _require_name(self.name, "Reference.name")
        if self.default is not None:
            _check_segments(self.default, "Reference.default")


Segment = Literal | Reference


def _check_segments(segments: object, what: str) -> None:
    if not isinstance(segments, tuple):
        raise TypeError(f"{what} must be a tuple of segments, not {type(segments).__name__}")
    for segment in segments:
        if not isinstance(segment, (Literal, Reference)):
            raise TypeError(
                f"{what} items must be Literal or Reference, not {type(segment).__name__}"
            )


@dataclass(frozen=True)
class Template:
    """A parsed template: its segments in order."""

    segments: tuple[Segment, ...]

    def __post_init__(self) -> None:
        _check_segments(self.segments, "Template.segments")


@dataclass(frozen=True)
class ResolvedEnv:
    """Resolved values as ``(name, value)`` pairs sorted by name."""

    values: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.values, tuple):
            raise TypeError(f"ResolvedEnv.values must be a tuple, not {type(self.values).__name__}")
        for pair in self.values:
            if not (isinstance(pair, tuple) and len(pair) == 2):
                raise TypeError("ResolvedEnv.values items must be (name, value) pairs")
            _require_name(pair[0], "ResolvedEnv name")
            _require_str(pair[1], "ResolvedEnv value")

    def as_dict(self) -> dict[str, str]:
        """Return the values as a new dict in name order."""
        return dict(self.values)


def _parse_segments(text: str, pos: int, depth: int) -> tuple[list[Segment], int]:
    """Parse literal text and references; inside a default (depth > 0) stop at ``}``."""
    if depth > MAX_NESTING:
        raise EnvSyntaxError(f"defaults nested deeper than {MAX_NESTING}", pos)
    segments: list[Segment] = []
    buf: list[str] = []
    end = len(text)
    while pos < end:
        ch = text[pos]
        if depth and ch == "}":
            break
        if text.startswith("${", pos):
            if buf:
                segments.append(Literal("".join(buf)))
                buf = []
            reference, pos = _parse_reference(text, pos, depth)
            segments.append(reference)
            continue
        buf.append(ch)
        pos += 1
    if depth and pos >= end:
        raise EnvSyntaxError("unterminated default; expected '}'", pos)
    if buf:
        segments.append(Literal("".join(buf)))
    return segments, pos


def _parse_reference(text: str, pos: int, depth: int) -> tuple[Reference, int]:
    """Parse one reference starting at the ``${`` at ``pos``."""
    pos += 2
    match = _NAME_PREFIX.match(text, pos)
    if match is None:
        raise EnvSyntaxError("expected a variable name after '${'", pos)
    name = match.group()
    pos = match.end()
    if text.startswith(":-", pos):
        default, pos = _parse_segments(text, pos + 2, depth + 1)
        if pos >= len(text) or text[pos] != "}":
            raise EnvSyntaxError("expected '}' to close reference", pos)
        return Reference(name, tuple(default)), pos + 1
    if text.startswith("}", pos):
        return Reference(name, None), pos + 1
    raise EnvSyntaxError("expected ':-' or '}' after variable name", pos)


def parse_template(text: str) -> Template:
    """Parse one template string into a ``Template``.

    Raises ``TypeError`` if ``text`` is not a str and ``EnvSyntaxError`` if a
    reference is unterminated, has no valid name, or is nested too deeply.
    """
    _require_str(text, "template")
    segments, _ = _parse_segments(text, 0, 0)
    return Template(tuple(segments))


def _references(segments: tuple[Segment, ...]) -> Iterator[str]:
    """Yield every referenced name, including those inside defaults."""
    for segment in segments:
        if isinstance(segment, Reference):
            yield segment.name
            if segment.default is not None:
                yield from _references(segment.default)


def _find_cycle(graph: dict[str, set[str]]) -> tuple[str, ...] | None:
    """Return one cycle (first node repeated at the end) or None.

    Nodes that cannot reach a cycle are peeled off first; every survivor has a
    successor among the survivors, so walking successors must revisit a node.
    """
    outdeg = {node: len(succs) for node, succs in graph.items()}
    preds: dict[str, list[str]] = {node: [] for node in graph}
    for node, succs in graph.items():
        for succ in succs:
            preds[succ].append(node)
    queue = deque(sorted(node for node, count in outdeg.items() if count == 0))
    removed: set[str] = set()
    while queue:
        node = queue.popleft()
        removed.add(node)
        for pred in preds[node]:
            outdeg[pred] -= 1
            if outdeg[pred] == 0:
                queue.append(pred)
    remaining = set(graph) - removed
    if not remaining:
        return None
    node = min(remaining)
    path = [node]
    seen = {node: 0}
    while True:
        nxt = min(graph[path[-1]] & remaining)
        if nxt in seen:
            return tuple(path[seen[nxt]:]) + (nxt,)
        seen[nxt] = len(path)
        path.append(nxt)


@dataclass
class _Context:
    templates: dict[str, Template]
    environ: dict[str, str]
    strict: bool
    missing: set[str]
    resolved: dict[str, str]


def _lookup(name: str, chain: tuple[str, ...], ctx: _Context) -> Generator[Any, Any, str | None]:
    if name in ctx.templates:
        if name not in ctx.resolved:
            ctx.resolved[name] = yield _evaluate(ctx.templates[name].segments, chain + (name,), ctx)
        return ctx.resolved[name]
    return ctx.environ.get(name)


def _evaluate(
    segments: tuple[Segment, ...], chain: tuple[str, ...], ctx: _Context
) -> Generator[Any, Any, str]:
    parts: list[str] = []
    for segment in segments:
        if isinstance(segment, Literal):
            parts.append(segment.text)
            continue
        value = yield _lookup(segment.name, chain, ctx)
        if value is None:
            if segment.default is not None:
                value = yield _evaluate(segment.default, chain, ctx)
            elif ctx.strict:
                raise EnvMissingKeyError(segment.name, chain)
            else:
                ctx.missing.add(segment.name)
                value = ""
        parts.append(value)
    return "".join(parts)


def _drive(root: Generator[Any, Any, Any]) -> Any:
    """Run nested evaluation generators on an explicit stack (no Python recursion)."""
    stack = [root]
    value: Any = None
    while True:
        try:
            child = stack[-1].send(value)
        except StopIteration as done:
            stack.pop()
            if not stack:
                return done.value
            value = done.value
            continue
        stack.append(child)
        value = None


def _check_inputs(
    templates: Mapping[str, str], environ: Mapping[str, str] | None
) -> tuple[dict[str, Template], dict[str, str]]:
    if not isinstance(templates, Mapping):
        raise TypeError(f"templates must be a Mapping, not {type(templates).__name__}")
    parsed: dict[str, Template] = {}
    for key, text in templates.items():
        name = _require_name(key, "template key")
        parsed[name] = parse_template(text)
    base: dict[str, str] = {}
    if environ is not None:
        if not isinstance(environ, Mapping):
            raise TypeError(f"environ must be a Mapping or None, not {type(environ).__name__}")
        for key, value in environ.items():
            base[_require_name(key, "environ key")] = _require_str(value, "environ value")
    return parsed, base


def _evaluate_all(
    templates: Mapping[str, str], environ: Mapping[str, str] | None, strict: bool
) -> tuple[dict[str, str], set[str]]:
    parsed, base = _check_inputs(templates, environ)
    graph = {name: set(_references(tpl.segments)) & parsed.keys() for name, tpl in parsed.items()}
    cycle = _find_cycle(graph)
    if cycle is not None:
        raise EnvCycleError(cycle)
    ctx = _Context(parsed, base, strict, set(), {})
    values = {name: _drive(_lookup(name, (), ctx)) for name in sorted(parsed)}
    return values, ctx.missing


def resolve_env_templates(
    templates: Mapping[str, str], environ: Mapping[str, str] | None = None
) -> ResolvedEnv:
    """Resolve every template in ``templates`` against ``environ``.

    ``templates`` maps valid variable names to template text; ``environ`` is the
    optional base layer (``None`` means empty). Templates take precedence over
    ``environ``. Raises ``EnvCycleError`` for cyclic references and
    ``EnvMissingKeyError`` for an undefined key without a default.
    """
    values, _ = _evaluate_all(templates, environ, strict=True)
    return ResolvedEnv(tuple(sorted(values.items())))


def missing_keys(
    templates: Mapping[str, str], environ: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    """Return the sorted, unique undefined keys that resolution would need.

    Same validation and cycle checks as ``resolve_env_templates``, but missing
    keys are collected rather than raised.
    """
    _, missing = _evaluate_all(templates, environ, strict=False)
    return tuple(sorted(missing))
