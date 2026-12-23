"""Parse PEP 508 dependency strings and list a ``pyproject.toml``'s dependencies.

``parse_requirement`` turns one dependency string such as
``"Requests[Security,socks] >= 2.8.1, < 3 ; python_version < '3.12'"`` into a
:class:`Requirement` holding:

- ``name``: the PEP 503 normalized project name (``requests``);
- ``extras``: normalized, de-duplicated and sorted extra names;
- ``specifiers``: version clauses in input order with whitespace removed
  (``(">=2.8.1", "<3")``);
- ``url``: the direct reference of a ``name @ url`` requirement, if any;
- ``marker``: the environment marker re-rendered with canonical spacing and
  double-quoted strings (``'python_version < "3.12"'``), or ``None``.

``list_dependencies`` applies the parser to ``project.dependencies`` and every
``project.optional-dependencies`` group of a parsed ``pyproject.toml`` and
returns the results sorted by ``(group, name, specifiers, marker, extras, url)``,
so the same dependencies always produce identical output regardless of order.

Malformed input raises :class:`DependencyParseError` (a :class:`ValueError`);
values of the wrong type raise :class:`TypeError`.  Only the Python standard
library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MARKER_VARIABLES",
    "DependencyParseError",
    "Requirement",
    "list_dependencies",
    "normalize_name",
    "parse_requirement",
]

# Environment marker variables defined by PEP 508 (plus the ``extra`` marker).
MARKER_VARIABLES: frozenset[str] = frozenset(
    {
        "extra",
        "implementation_name",
        "implementation_version",
        "os_name",
        "platform_machine",
        "platform_python_implementation",
        "platform_release",
        "platform_system",
        "platform_version",
        "python_full_version",
        "python_version",
        "sys_platform",
    }
)

_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_NAME_SEPARATORS = re.compile(r"[-_.]+")
_SPECIFIER = re.compile(r"(~=|===|==|!=|<=|>=|<|>)\s*([A-Za-z0-9_.*+!-]+)")
_VERSION = re.compile(r"[A-Za-z0-9_.+!-]+(?:\.\*)?")
_MARKER_TOKEN = re.compile(
    r"""\s*(?:
        (?P<string>'[^']*'|"[^"]*")
        |(?P<op>===|==|!=|<=|>=|~=|<|>|not\s+in\b|in\b)
        |(?P<bool>and\b|or\b)
        |(?P<paren>[()])
        |(?P<word>[A-Za-z_][A-Za-z0-9_.]*)
    )""",
    re.VERBOSE,
)


class DependencyParseError(ValueError):
    """Raised when a dependency string or dependency table is malformed."""


@dataclass(frozen=True)
class Requirement:
    """One parsed PEP 508 requirement."""

    name: str
    extras: tuple[str, ...] = ()
    specifiers: tuple[str, ...] = ()
    url: str | None = None
    marker: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""
        return {
            "name": self.name,
            "extras": list(self.extras),
            "specifiers": list(self.specifiers),
            "url": self.url,
            "marker": self.marker,
        }


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a project or extra name."""
    if not isinstance(name, str):
        raise TypeError(f"name must be a str, got {type(name).__name__}")
    stripped = name.strip()
    if not _NAME.fullmatch(stripped):
        raise DependencyParseError(f"invalid name: {name!r}")
    return _NAME_SEPARATORS.sub("-", stripped).lower()


def _parse_extras(body: str, text: str) -> tuple[str, ...]:
    items = [item.strip() for item in body.split(",")]
    if items == [""]:
        return ()
    if "" in items:
        raise DependencyParseError(f"empty extra name in {text!r}")
    return tuple(sorted({normalize_name(item) for item in items}))


def _parse_specifiers(body: str, text: str) -> tuple[str, ...]:
    if body.startswith("("):
        if not body.endswith(")"):
            raise DependencyParseError(f"unbalanced parentheses in {text!r}")
        body = body[1:-1].strip()
    if not body:
        return ()
    clauses: list[str] = []
    for clause in body.split(","):
        match = _SPECIFIER.fullmatch(clause.strip())
        if match is None or not _VERSION.fullmatch(match.group(2)):
            raise DependencyParseError(f"invalid version specifier {clause.strip()!r} in {text!r}")
        op, version = match.groups()
        if version.endswith(".*") and op not in ("==", "!="):
            raise DependencyParseError(f"wildcard version only allowed with == or != in {text!r}")
        clauses.append(op + version)
    return tuple(clauses)


def _tokenize_marker(marker: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(marker):
        if marker[pos:].isspace():
            break
        match = _MARKER_TOKEN.match(marker, pos)
        if match is None:
            raise DependencyParseError(f"invalid marker syntax near {marker[pos:].strip()!r}")
        kind = match.lastgroup or ""
        value = match.group(kind)
        if kind == "word" and value not in MARKER_VARIABLES:
            raise DependencyParseError(f"unknown marker variable {value!r}")
        if kind == "op":
            value = " ".join(value.split())
        tokens.append((kind, value))
        pos = match.end()
    return tokens


def _render_value(kind: str, value: str) -> str:
    if kind == "string":
        inner = value[1:-1]
        return f"'{inner}'" if '"' in inner else f'"{inner}"'
    return value


class _MarkerParser:
    """Recursive-descent parser for the PEP 508 marker grammar."""

    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens = tokens
        self._pos = 0

    def parse(self) -> str:
        if not self._tokens:
            raise DependencyParseError("empty environment marker")
        rendered = self._expression()
        if self._pos != len(self._tokens):
            raise DependencyParseError(f"unexpected marker token {self._tokens[self._pos][1]!r}")
        return rendered

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _take(self) -> tuple[str, str]:
        token = self._peek()
        if token is None:
            raise DependencyParseError("unexpected end of environment marker")
        self._pos += 1
        return token

    def _expression(self) -> str:
        parts = [self._atom()]
        while (token := self._peek()) is not None and token[0] == "bool":
            self._pos += 1
            parts.extend([token[1], self._atom()])
        return " ".join(parts)

    def _atom(self) -> str:
        token = self._take()
        if token == ("paren", "("):
            inner = self._expression()
            if self._take() != ("paren", ")"):
                raise DependencyParseError("unbalanced parentheses in environment marker")
            return f"({inner})"
        left = self._value(token)
        op_kind, op = self._take()
        if op_kind != "op":
            raise DependencyParseError(f"expected marker operator, got {op!r}")
        right = self._value(self._take())
        return f"{left} {op} {right}"

    @staticmethod
    def _value(token: tuple[str, str]) -> str:
        kind, value = token
        if kind not in ("string", "word"):
            raise DependencyParseError(f"expected marker variable or string, got {value!r}")
        return _render_value(kind, value)


def _parse_marker(marker: str) -> str:
    return _MarkerParser(_tokenize_marker(marker)).parse()


def parse_requirement(text: str) -> Requirement:
    """Parse one PEP 508 dependency string into a :class:`Requirement`."""
    if not isinstance(text, str):
        raise TypeError(f"requirement must be a str, got {type(text).__name__}")
    stripped = text.strip()
    if not stripped:
        raise DependencyParseError("requirement string is empty")

    name_match = _NAME.match(stripped)
    if name_match is None:
        raise DependencyParseError(f"requirement does not start with a valid name: {text!r}")
    name = normalize_name(name_match.group())
    rest = stripped[name_match.end() :].lstrip()

    extras: tuple[str, ...] = ()
    if rest.startswith("["):
        close = rest.find("]")
        if close == -1:
            raise DependencyParseError(f"unclosed extras bracket in {text!r}")
        extras = _parse_extras(rest[1:close], text)
        rest = rest[close + 1 :].lstrip()

    url: str | None = None
    specifiers: tuple[str, ...] = ()
    marker_text: str | None = None
    if rest.startswith("@"):
        # PEP 508: a URL ends at whitespace, so a marker needs " ;" after it.
        url, _, tail = rest[1:].strip().partition(" ")
        if not url or url.startswith(";"):
            raise DependencyParseError(f"missing URL after '@' in {text!r}")
        tail = tail.strip()
        if tail:
            if not tail.startswith(";"):
                raise DependencyParseError(f"unexpected text after URL in {text!r}")
            marker_text = tail[1:]
    else:
        spec_text, sep, marker_part = rest.partition(";")
        specifiers = _parse_specifiers(spec_text.strip(), text)
        if sep:
            marker_text = marker_part

    marker = _parse_marker(marker_text) if marker_text is not None else None
    return Requirement(name=name, extras=extras, specifiers=specifiers, url=url, marker=marker)


def _parse_group(label: str, group: str | None, entries: Any) -> list[tuple[str | None, Requirement]]:
    if not isinstance(entries, list):
        raise DependencyParseError(f"{label} must be a list of strings")
    parsed: list[tuple[str | None, Requirement]] = []
    for entry in entries:
        if not isinstance(entry, str):
            raise DependencyParseError(f"{label} contains non-string entry {entry!r}")
        parsed.append((group, parse_requirement(entry)))
    return parsed


def list_dependencies(pyproject: Mapping[str, Any]) -> list[dict[str, Any]]:
    """List every dependency declared in a parsed ``pyproject.toml`` mapping.

    Each item is :meth:`Requirement.to_dict` plus a ``group`` key: ``None`` for
    ``project.dependencies`` and the normalized extra name for each
    ``project.optional-dependencies`` group.  A missing ``[project]`` table or
    missing dependency keys yield an empty list.
    """
    if not isinstance(pyproject, Mapping):
        raise TypeError(f"pyproject must be a mapping, got {type(pyproject).__name__}")
    project = pyproject.get("project", {})
    if not isinstance(project, Mapping):
        raise DependencyParseError("[project] must be a table")

    found = _parse_group("project.dependencies", None, project.get("dependencies", []))

    optional = project.get("optional-dependencies", {})
    if not isinstance(optional, Mapping):
        raise DependencyParseError("[project.optional-dependencies] must be a table")
    for group, entries in optional.items():
        label = f"project.optional-dependencies.{group}"
        found.extend(_parse_group(label, normalize_name(group), entries))

    def sort_key(
        item: tuple[str | None, Requirement],
    ) -> tuple[bool, str, str, tuple[str, ...], str, tuple[str, ...], str]:
        group, req = item
        return (
            group is not None,
            group or "",
            req.name,
            req.specifiers,
            req.marker or "",
            req.extras,
            req.url or "",
        )

    found.sort(key=sort_key)
    return [{"group": group, **req.to_dict()} for group, req in found]
