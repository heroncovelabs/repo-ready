"""Resolve layered environment variable templates of the form ``${VAR:-default}``.

Templates are plain strings in which ``${NAME}`` refers to the variable
``NAME`` and ``${NAME:-default}`` falls back to ``default`` when ``NAME`` is
unset or empty (shell semantics).  Defaults may themselves contain references,
and so may the values of variables.

Variables come from *layers*: a sequence of mappings ordered from lowest to
highest precedence.  A name is looked up from the last layer backwards, so a
later layer overrides an earlier one.

Resolution is deterministic and stdlib-only:

- a reference cycle (``A -> B -> A``) raises :class:`EnvCycleError` naming the
  chain of variables involved;
- a reference to an unset variable without a default raises
  :class:`EnvMissingError` naming the variable and the chain that reached it;
- :func:`find_missing` reports every such unresolved name without raising;
- :func:`resolve_all` returns a dict whose keys are sorted.

Malformed templates, malformed layers and wrongly typed arguments raise
:class:`EnvResolveError` (a ``ValueError``) or ``TypeError`` before any
lookup happens.  Error messages name variables and positions, never values.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "EnvCycleError",
    "EnvMissingError",
    "EnvResolveError",
    "Reference",
    "Literal",
    "find_missing",
    "parse_template",
    "referenced_names",
    "resolve_all",
    "resolve_value",
]

DEFAULT_MAX_DEPTH = 64
"""Maximum number of nested variable expansions before resolution gives up."""

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MAX_TEMPLATE_LENGTH = 1 << 20


class EnvResolveError(ValueError):
    """Base error for malformed templates, layers or resolution failures."""


class EnvCycleError(EnvResolveError):
    """Raised when variable references form a cycle.

    ``chain`` lists the variable names from the first repeated name onward,
    e.g. ``("A", "B", "A")``.
    """

    def __init__(self, chain: tuple[str, ...]) -> None:
        self.chain = chain
        super().__init__("reference cycle: " + " -> ".join(chain))


class EnvMissingError(EnvResolveError):
    """Raised when a variable is unset and has no default.

    ``name`` is the unresolved variable; ``chain`` lists the variables whose
    expansion led to it, outermost first (empty for a top-level reference).
    """

    def __init__(self, name: str, chain: tuple[str, ...]) -> None:
        self.name = name
        self.chain = chain
        where = f" (referenced from {' -> '.join(chain)})" if chain else ""
        super().__init__(f"missing environment variable {name!r}{where}")


@dataclass(frozen=True)
class Literal:
    """Plain text inside a template."""

    text: str


@dataclass(frozen=True)
class Reference:
    """A ``${name}`` or ``${name:-default}`` reference.

    ``default`` is ``None`` when no ``:-`` clause was given; otherwise it is a
    tuple of nodes (which may contain nested references).
    """

    name: str
    default: tuple["Node", ...] | None = None


Node = Literal | Reference


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #


def _check_template(template: object) -> str:
    if not isinstance(template, str):
        raise TypeError(f"template must be str, not {type(template).__name__}")
    if len(template) > _MAX_TEMPLATE_LENGTH:
        raise EnvResolveError(f"template longer than {_MAX_TEMPLATE_LENGTH} characters")
    return str(template)


def _check_max_depth(max_depth: object) -> int:
    if type(max_depth) is not int:
        raise TypeError(f"max_depth must be int, not {type(max_depth).__name__}")
    if max_depth < 1:
        raise ValueError("max_depth must be at least 1")
    return max_depth


def _check_layers(layers: object) -> tuple[Mapping[str, str], ...]:
    if isinstance(layers, (str, bytes, bytearray)) or not isinstance(layers, Sequence):
        raise TypeError(f"layers must be a sequence of mappings, not {type(layers).__name__}")
    checked: list[Mapping[str, str]] = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise TypeError(f"layer {index} must be a mapping, not {type(layer).__name__}")
        for key, value in layer.items():
            if type(key) is not str or _NAME_RE.fullmatch(key) is None:
                raise EnvResolveError(f"layer {index} has an invalid variable name at key {key!r}")
            if type(value) is not str:
                raise TypeError(
                    f"layer {index} value for {key!r} must be str, not {type(value).__name__}"
                )
        checked.append(layer)
    return tuple(checked)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0

    def _error(self, message: str, position: int) -> EnvResolveError:
        return EnvResolveError(f"{message} at position {position}")

    def parse_top(self) -> tuple[Node, ...]:
        nodes = self._parse_seq(in_default=False)
        return nodes

    def _parse_seq(self, in_default: bool) -> tuple[Node, ...]:
        nodes: list[Node] = []
        buf: list[str] = []

        def flush() -> None:
            if buf:
                nodes.append(Literal("".join(buf)))
                buf.clear()

        text = self.text
        while self.pos < len(text):
            char = text[self.pos]
            if in_default and char == "}":
                break
            if char == "$" and text.startswith("${", self.pos):
                flush()
                nodes.append(self._parse_reference())
                continue
            buf.append(char)
            self.pos += 1
        flush()
        if in_default and self.pos >= len(text):
            raise self._error("unterminated default in reference", self.pos)
        return tuple(nodes)

    def _parse_reference(self) -> Reference:
        start = self.pos
        self.pos += 2  # skip "${"
        match = _NAME_RE.match(self.text, self.pos)
        if match is None:
            raise self._error("expected variable name after '${'", start)
        name = match.group(0)
        self.pos = match.end()
        if self.text.startswith("}", self.pos):
            self.pos += 1
            return Reference(name)
        if self.text.startswith(":-", self.pos):
            self.pos += 2
            default = self._parse_seq(in_default=True)
            if not self.text.startswith("}", self.pos):  # pragma: no cover - guarded above
                raise self._error("unterminated reference", start)
            self.pos += 1
            return Reference(name, default)
        raise self._error(f"unterminated or malformed reference to {name!r}", start)


def parse_template(template: str) -> tuple[Node, ...]:
    """Parse ``template`` into literal and reference nodes.

    Raises :class:`EnvResolveError` for an unterminated ``${``, an invalid
    variable name, or an unterminated default.  A ``$`` not followed by ``{``
    and a ``}`` outside a default are plain text.
    """
    checked = _check_template(template)
    return _Parser(checked).parse_top()


def _iter_references(nodes: tuple[Node, ...]):
    for node in nodes:
        if isinstance(node, Reference):
            yield node
            if node.default is not None:
                yield from _iter_references(node.default)


def referenced_names(template: str) -> tuple[str, ...]:
    """Return the sorted, de-duplicated variable names referenced by ``template``.

    Names inside defaults are included.  The result does not depend on which
    variables are set.
    """
    nodes = parse_template(template)
    return tuple(sorted({ref.name for ref in _iter_references(nodes)}))


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


class _Resolver:
    def __init__(
        self,
        layers: tuple[Mapping[str, str], ...],
        max_depth: int,
        missing: set[str] | None,
    ) -> None:
        self.layers = layers
        self.max_depth = max_depth
        # ``None`` means raise on the first missing variable; otherwise collect.
        self.missing = missing
        self.stack: list[str] = []
        self._parsed: dict[str, tuple[Node, ...]] = {}

    def _lookup(self, name: str) -> str | None:
        for layer in reversed(self.layers):
            if name in layer:
                return layer[name]
        return None

    def eval_nodes(self, nodes: tuple[Node, ...]) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, Literal):
                parts.append(node.text)
            else:
                parts.append(self.eval_reference(node))
        return "".join(parts)

    def eval_reference(self, ref: Reference) -> str:
        if ref.name in self.stack:
            raise EnvCycleError(tuple(self.stack[self.stack.index(ref.name):]) + (ref.name,))
        if len(self.stack) >= self.max_depth:
            raise EnvResolveError(f"variable expansion deeper than {self.max_depth} levels")
        self.stack.append(ref.name)
        try:
            value = self._lookup(ref.name)
            # Defined and non-empty, or defined-empty with no default: use the value.
            if value is not None and (value or ref.default is None):
                return self.eval_nodes(self._parse_value(ref.name, value))
            # Unset, or empty with a ``:-`` default: use the default.
            if ref.default is not None:
                return self.eval_nodes(ref.default)
            if self.missing is None:
                raise EnvMissingError(ref.name, tuple(self.stack[:-1]))
            self.missing.add(ref.name)
            return ""
        finally:
            self.stack.pop()

    def eval_defined(self, name: str) -> str:
        """Expand the effective value of ``name`` (which must be defined, possibly empty)."""
        value = self._lookup(name)
        if value is None:
            raise EnvMissingError(name, ())
        self.stack = [name]
        try:
            return self.eval_nodes(self._parse_value(name, value))
        finally:
            self.stack = []

    def _parse_value(self, name: str, value: str) -> tuple[Node, ...]:
        cached = self._parsed.get(name)
        if cached is None:
            try:
                cached = parse_template(value)
            except EnvResolveError as exc:
                raise EnvResolveError(f"value of {name!r} is malformed: {exc}") from None
            self._parsed[name] = cached
        return cached


def resolve_value(
    template: str,
    layers: Sequence[Mapping[str, str]] = (),
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> str:
    """Expand every reference in ``template`` against ``layers``.

    Raises :class:`EnvMissingError` for an unset variable without a default,
    :class:`EnvCycleError` for a reference cycle, and :class:`EnvResolveError`
    for malformed input or when expansion exceeds ``max_depth`` levels.
    """
    checked_layers = _check_layers(layers)
    depth = _check_max_depth(max_depth)
    nodes = parse_template(template)
    return _Resolver(checked_layers, depth, None).eval_nodes(nodes)


def find_missing(
    template: str,
    layers: Sequence[Mapping[str, str]] = (),
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> tuple[str, ...]:
    """Return the sorted names that ``template`` needs but cannot resolve.

    Unlike :func:`resolve_value` this does not raise for missing variables; it
    still raises for malformed input and reference cycles.
    """
    checked_layers = _check_layers(layers)
    depth = _check_max_depth(max_depth)
    nodes = parse_template(template)
    missing: set[str] = set()
    _Resolver(checked_layers, depth, missing).eval_nodes(nodes)
    return tuple(sorted(missing))


def resolve_all(
    layers: Sequence[Mapping[str, str]],
    *,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> dict[str, str]:
    """Resolve every variable defined in any layer, returning a dict sorted by name.

    Each effective value (the highest-precedence definition) is expanded with
    the same rules as :func:`resolve_value`.  Empty values resolve to ``""``.
    """
    checked_layers = _check_layers(layers)
    depth = _check_max_depth(max_depth)
    names: set[str] = set()
    for layer in checked_layers:
        names.update(layer.keys())
    resolver = _Resolver(checked_layers, depth, None)
    result: dict[str, str] = {}
    for name in sorted(names):
        resolver.stack = []
        result[name] = resolver.eval_defined(name)
    return result
