"""Resolve layered environment variable templates (variant d30a-196).

Layers are mappings of variable names to template strings. Later layers
override earlier ones; the merged templates are then expanded against each
other. The template syntax is a strict subset of POSIX shell expansion:

- ``${NAME}`` expands to the resolved value of ``NAME``;
- ``${NAME:-default}`` expands to ``default`` when ``NAME`` is undefined or
  resolves to the empty string (``default`` may itself contain references and
  is only evaluated when used);
- ``$$`` is a literal ``$``; any other ``$`` is malformed.

Malformed input raises :class:`EnvResolveError`. Unresolvable variables never
raise from :func:`resolve_env`; they are reported as :class:`ResolveIssue`
diagnostics (a missing reference or a reference cycle) in key order.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

MISSING = "missing"
CYCLE = "cycle"

MAX_CHAIN = 64
MAX_NESTING = 8

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class EnvResolveError(ValueError):
    """Raised for malformed layers or templates, or unresolved variables."""


@dataclass(frozen=True)
class _Ref:
    name: str
    default: tuple[str | _Ref, ...] | None


_Template = tuple[str | _Ref, ...]


@dataclass(frozen=True)
class ResolveIssue:
    """Why ``key`` could not be resolved.

    ``chain`` starts at ``key`` and follows references to the root cause: for
    ``missing`` it ends with the undefined name, for ``cycle`` it ends with the
    first repeated name.
    """

    key: str
    kind: str
    chain: tuple[str, ...]

    @property
    def message(self) -> str:
        path = " -> ".join(self.chain)
        if self.kind == MISSING:
            return f"{self.key}: missing variable {self.chain[-1]!r} ({path})"
        return f"{self.key}: reference cycle ({path})"


@dataclass(frozen=True)
class ResolveResult:
    """Resolved values and issues, both ordered by variable name."""

    values: Mapping[str, str] = field(default_factory=dict)
    issues: tuple[ResolveIssue, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues

    def require(self) -> dict[str, str]:
        """Return the values, or raise listing every issue."""
        if self.issues:
            raise EnvResolveError("; ".join(issue.message for issue in self.issues))
        return dict(self.values)


def merge_layers(layers: Sequence[Mapping[str, str]]) -> dict[str, str]:
    """Return the layers merged (later wins) and validated, ordered by name."""
    if isinstance(layers, (str, bytes, Mapping)) or not isinstance(layers, Sequence):
        raise EnvResolveError("layers must be a sequence of mappings")
    merged: dict[str, str] = {}
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            raise EnvResolveError(f"layer {index} must be a mapping, got {type(layer).__name__}")
        for key, value in layer.items():
            if not isinstance(key, str) or not _NAME_RE.fullmatch(key):
                raise EnvResolveError(f"layer {index}: invalid variable name {key!r}")
            if not isinstance(value, str):
                raise EnvResolveError(f"layer {index}: value of {key} must be a string")
            if "\x00" in value:
                raise EnvResolveError(f"layer {index}: value of {key} contains a NUL byte")
            merged[key] = value
    return dict(sorted(merged.items()))


def resolve_env(layers: Sequence[Mapping[str, str]]) -> ResolveResult:
    """Merge ``layers`` and expand every template.

    Raises :class:`EnvResolveError` for malformed layers or templates, or when
    a reference chain is longer than ``MAX_CHAIN``.
    """
    templates: dict[str, _Template] = {}
    for key, value in merge_layers(layers).items():
        try:
            templates[key] = _parse_template(value)
        except EnvResolveError as error:
            raise EnvResolveError(f"{key}: {error}") from None

    resolver = _Resolver(templates)
    values: dict[str, str] = {}
    issues: list[ResolveIssue] = []
    for key in templates:
        try:
            values[key] = resolver.value_of(key)
        except _Unresolved as failure:
            issues.append(ResolveIssue(key, failure.kind, failure.chain))
    return ResolveResult(values=values, issues=tuple(issues))


def _parse_template(text: str) -> _Template:
    nodes, _ = _parse(text, 0, 0)
    return nodes


def _parse(text: str, pos: int, nesting: int) -> tuple[_Template, int]:
    """Parse from ``pos``; inside a default (``nesting > 0``) stop at ``}``."""
    nodes: list[str | _Ref] = []
    literal: list[str] = []
    while pos < len(text):
        char = text[pos]
        if char == "}" and nesting:
            break
        if char != "$":
            literal.append(char)
            pos += 1
            continue
        following = text[pos + 1 : pos + 2]
        if following == "$":
            literal.append("$")
            pos += 2
            continue
        if following != "{":
            raise EnvResolveError(f"bare '$' at offset {pos}; write '$$' for a literal '$'")
        if literal:
            nodes.append("".join(literal))
            literal = []
        ref, pos = _parse_ref(text, pos + 2, nesting)
        nodes.append(ref)
    if literal:
        nodes.append("".join(literal))
    return tuple(nodes), pos


def _parse_ref(text: str, start: int, nesting: int) -> tuple[_Ref, int]:
    match = _NAME_RE.match(text, start)
    if match is None:
        raise EnvResolveError(f"invalid variable name at offset {start}")
    name, pos = match.group(), match.end()
    if pos >= len(text):
        raise EnvResolveError(f"unterminated reference to {name!r}")
    if text[pos] == "}":
        return _Ref(name, None), pos + 1
    if not text.startswith(":-", pos):
        raise EnvResolveError(f"expected '}}' or ':-' after {name!r} at offset {pos}")
    if nesting >= MAX_NESTING:
        raise EnvResolveError(f"defaults nested deeper than {MAX_NESTING}")
    default, pos = _parse(text, pos + 2, nesting + 1)
    if pos >= len(text):
        raise EnvResolveError(f"unterminated reference to {name!r}")
    return _Ref(name, default), pos + 1


class _Unresolved(Exception):
    def __init__(self, kind: str, chain: tuple[str, ...]) -> None:
        super().__init__(kind, chain)
        self.kind = kind
        self.chain = chain


class _Resolver:
    def __init__(self, templates: dict[str, _Template]) -> None:
        self._templates = templates
        self._values: dict[str, str] = {}
        self._failures: dict[str, _Unresolved] = {}
        self._stack: list[str] = []

    def value_of(self, key: str) -> str:
        if key in self._values:
            return self._values[key]
        if key in self._failures:
            raise self._failures[key]
        if key in self._stack:
            cycle = (*self._stack[self._stack.index(key) :], key)
            raise _Unresolved(CYCLE, cycle)
        if len(self._stack) >= MAX_CHAIN:
            raise EnvResolveError(f"reference chain longer than {MAX_CHAIN} at {key!r}")
        self._stack.append(key)
        try:
            value = self._render(self._templates[key])
        except _Unresolved as failure:
            self._failures[key] = _Unresolved(failure.kind, _extend(key, failure.chain))
            raise self._failures[key] from None
        finally:
            self._stack.pop()
        self._values[key] = value
        return value

    def _render(self, nodes: _Template) -> str:
        parts: list[str] = []
        for node in nodes:
            if isinstance(node, str):
                parts.append(node)
                continue
            if node.name in self._templates:
                value = self.value_of(node.name)
            elif node.default is None:
                raise _Unresolved(MISSING, (node.name,))
            else:
                value = ""
            if not value and node.default is not None:
                value = self._render(node.default)
            parts.append(value)
        return "".join(parts)


def _extend(key: str, chain: tuple[str, ...]) -> tuple[str, ...]:
    """Return ``chain`` as seen from ``key``, which references its first name.

    When ``key`` already lies on the cycle, the cycle is rotated to start and
    end at ``key`` instead of growing.
    """
    if key not in chain:
        return (key, *chain)
    index = chain.index(key)
    return (*chain[index:], *chain[1 : index + 1])
