"""Parse PEP 508 dependency strings and list ``pyproject.toml`` dependencies.

``parse_requirement`` turns one PEP 508 string such as
``"Requests[security] (>=2.8.1,==2.8.*) ; python_version < '3.8'"`` into a
frozen :class:`Requirement` holding the normalized (PEP 503) project name,
the normalized and sorted extras, the version specifiers, an optional direct
URL and the canonical environment marker.

``list_pyproject_dependencies`` reads ``root/pyproject.toml`` with
:mod:`tomllib` and parses every entry of ``project.dependencies`` and
``project.optional-dependencies``, in document order.

Malformed input never produces a partial result: it raises
:class:`RequirementError`, a :class:`ValueError` subclass.  Only the Python
standard library is used.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .pyproject_audit import PYPROJECT

__all__ = [
    "DependencyEntry",
    "Requirement",
    "RequirementError",
    "Specifier",
    "list_pyproject_dependencies",
    "normalize_name",
    "parse_marker",
    "parse_requirement",
    "parse_specifiers",
]


class RequirementError(ValueError):
    """Raised when a dependency string, marker or specifier set is invalid."""


@dataclass(frozen=True)
class Specifier:
    """One version clause such as ``>=1.2``."""

    operator: str
    version: str

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class Requirement:
    """A parsed PEP 508 dependency.

    ``name`` is the project name as written, ``normalized_name`` the PEP 503
    form.  ``extras`` are normalized, deduplicated and sorted.  ``specifiers``
    keep the order they were written in.  ``url`` is set for direct
    references (``name @ url``).  ``marker`` is the canonical marker text or
    ``None``.
    """

    name: str
    normalized_name: str
    extras: tuple[str, ...]
    specifiers: tuple[Specifier, ...]
    url: str | None
    marker: str | None


@dataclass(frozen=True)
class DependencyEntry:
    """A requirement together with the group it was declared in.

    ``group`` is ``None`` for ``project.dependencies`` and the optional
    dependency group name otherwise.
    """

    group: str | None
    requirement: Requirement


_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_NAME_PREFIX = re.compile(r"\s*(" + _NAME.pattern + r")")
_SEPARATORS = re.compile(r"[-_.]+")
_SPECIFIER = re.compile(r"(~=|===|==|!=|<=|>=|<|>)\s*([A-Za-z0-9][A-Za-z0-9.+!_*-]*)")
_RELEASE = re.compile(r"(\d+!)?\d+(\.\d+)+")

_MARKER_TOKEN = re.compile(
    r"\s*(?:"
    r"(?P<lparen>\()"
    r"|(?P<rparen>\))"
    r"|(?P<op>===|==|!=|~=|>=|<=|<|>)"
    r"|(?P<string>'[^']*'|\"[^\"]*\")"
    r"|(?P<name>[A-Za-z_][A-Za-z0-9_.]*)"
    r")"
)

# Environment variables allowed in markers (PEP 508), keyed by their
# canonical spelling.  Legacy dotted spellings map onto the canonical one.
MARKER_VARIABLES = frozenset(
    {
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
        "extra",
    }
)
_LEGACY_VARIABLES = {
    "os.name": "os_name",
    "sys.platform": "sys_platform",
    "platform.version": "platform_version",
    "platform.machine": "platform_machine",
    "platform.python_implementation": "platform_python_implementation",
}


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a project or extra name.

    Runs of ``-``, ``_`` and ``.`` collapse to a single ``-`` and the result
    is lowercased.  Raises :class:`RequirementError` for an invalid name.
    """
    if not _NAME.fullmatch(name):
        raise RequirementError(f"invalid project name: {name!r}")
    return _SEPARATORS.sub("-", name).lower()


def parse_specifiers(text: str) -> tuple[Specifier, ...]:
    """Parse a comma-separated version specifier set such as ``>=1,<2``.

    An empty or blank string gives an empty tuple.  Raises
    :class:`RequirementError` for any clause that is not a valid comparison.
    """
    stripped = text.strip()
    if not stripped:
        return ()
    specifiers: list[Specifier] = []
    for clause in stripped.split(","):
        match = _SPECIFIER.fullmatch(clause.strip())
        if match is None:
            raise RequirementError(f"invalid version specifier: {clause.strip()!r}")
        operator, version = match.group(1), match.group(2)
        if "*" in version:
            if operator not in ("==", "!="):
                raise RequirementError(f"wildcard not allowed with {operator!r}: {version!r}")
            if version.count("*") != 1 or not version.endswith(".*"):
                raise RequirementError(f"invalid wildcard version: {version!r}")
        if operator == "~=" and not _RELEASE.match(version):
            raise RequirementError(f"~= needs at least two release segments: {version!r}")
        specifiers.append(Specifier(operator, version))
    return tuple(specifiers)


def parse_marker(text: str) -> str:
    """Validate an environment marker and return its canonical form.

    The canonical form uses single spaces around operators and connectives,
    no spaces inside parentheses, and legacy variable names replaced by their
    canonical spelling.  Raises :class:`RequirementError` for invalid syntax,
    unknown variables or unknown operators.
    """
    if not text.strip():
        raise RequirementError("empty environment marker")
    parser = _MarkerParser(_tokenize_marker(text))
    canonical = parser.parse()
    return canonical


def _tokenize_marker(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while text[pos:].strip():
        match = _MARKER_TOKEN.match(text, pos)
        if match is None:
            raise RequirementError(f"unexpected character in marker {text!r} at offset {pos}")
        kind = match.lastgroup
        if kind is None:  # pragma: no cover - every alternative is named
            raise RequirementError(f"unexpected token in marker: {text!r}")
        tokens.append((kind, match.group(kind)))
        pos = match.end()
    return tokens


class _MarkerParser:
    """Recursive-descent parser for the PEP 508 marker grammar."""

    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens = tokens
        self._pos = 0

    def parse(self) -> str:
        if not self._tokens:
            raise RequirementError("empty environment marker")
        canonical = self._parse_or()
        if self._pos != len(self._tokens):
            raise RequirementError(f"unexpected token in marker: {self._tokens[self._pos][1]!r}")
        return canonical

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _at_keyword(self, keyword: str) -> bool:
        token = self._peek()
        return token is not None and token == ("name", keyword)

    def _parse_or(self) -> str:
        parts = [self._parse_and()]
        while self._at_keyword("or"):
            self._pos += 1
            parts.append(self._parse_and())
        return " or ".join(parts)

    def _parse_and(self) -> str:
        parts = [self._parse_atom()]
        while self._at_keyword("and"):
            self._pos += 1
            parts.append(self._parse_atom())
        return " and ".join(parts)

    def _parse_atom(self) -> str:
        token = self._peek()
        if token is None:
            raise RequirementError("incomplete environment marker")
        if token[0] == "lparen":
            self._pos += 1
            inner = self._parse_or()
            closing = self._peek()
            if closing is None or closing[0] != "rparen":
                raise RequirementError("unbalanced parenthesis in environment marker")
            self._pos += 1
            return f"({inner})"
        lhs = self._parse_value()
        operator = self._parse_operator()
        rhs = self._parse_value()
        return f"{lhs} {operator} {rhs}"

    def _parse_value(self) -> str:
        token = self._peek()
        if token is None:
            raise RequirementError("incomplete comparison in environment marker")
        kind, text = token
        if kind == "string":
            self._pos += 1
            return text
        if kind == "name" and text not in ("and", "or", "in", "not"):
            self._pos += 1
            variable = _LEGACY_VARIABLES.get(text, text)
            if variable not in MARKER_VARIABLES:
                raise RequirementError(f"unknown environment marker variable: {text!r}")
            return variable
        raise RequirementError(f"expected variable or string in marker, got {text!r}")

    def _parse_operator(self) -> str:
        token = self._peek()
        if token is None:
            raise RequirementError("missing operator in environment marker")
        if token[0] == "op":
            self._pos += 1
            return token[1]
        if token == ("name", "in"):
            self._pos += 1
            return "in"
        if token == ("name", "not") and self._pos + 1 < len(self._tokens):
            if self._tokens[self._pos + 1] == ("name", "in"):
                self._pos += 2
                return "not in"
        raise RequirementError(f"expected comparison operator in marker, got {token[1]!r}")


def _split_marker(text: str) -> tuple[str, str | None]:
    """Split on the first ``;`` outside quoted strings."""
    quote: str | None = None
    for index, char in enumerate(text):
        if quote is not None:
            if char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char == ";":
            return text[:index], text[index + 1 :]
    return text, None


def parse_requirement(text: str) -> Requirement:
    """Parse one PEP 508 dependency string.

    Accepts ``name``, ``name[extra,...]``, ``name specifiers``,
    ``name (specifiers)``, ``name @ url`` and any of these followed by
    ``; marker``.  A URL followed by a marker must have whitespace before
    the ``;``.  Raises :class:`RequirementError` for anything else.
    """
    if not isinstance(text, str):
        raise RequirementError(f"dependency must be a string, got {type(text).__name__}")
    left, marker_text = _split_marker(text)
    marker = parse_marker(marker_text) if marker_text is not None else None

    match = _NAME_PREFIX.match(left)
    if match is None:
        raise RequirementError(f"missing project name in {text!r}")
    name = match.group(1)
    rest = left[match.end() :].strip()

    extras: tuple[str, ...] = ()
    if rest.startswith("["):
        closing = rest.find("]")
        if closing == -1:
            raise RequirementError(f"unterminated extras in {text!r}")
        extras = _parse_extras(rest[1:closing], text)
        rest = rest[closing + 1 :].strip()

    url: str | None = None
    specifiers: tuple[Specifier, ...] = ()
    if rest.startswith("@"):
        url = rest[1:].strip()
        if not url or any(char.isspace() for char in url):
            raise RequirementError(f"invalid URL in {text!r}")
        if marker is not None and left and not left[-1].isspace():
            raise RequirementError(f"whitespace required before ';' after URL in {text!r}")
    elif rest.startswith("("):
        if not rest.endswith(")"):
            raise RequirementError(f"unterminated version specifier in {text!r}")
        specifiers = parse_specifiers(rest[1:-1])
    else:
        specifiers = parse_specifiers(rest)

    return Requirement(
        name=name,
        normalized_name=normalize_name(name),
        extras=extras,
        specifiers=specifiers,
        url=url,
        marker=marker,
    )


def _parse_extras(inner: str, text: str) -> tuple[str, ...]:
    if not inner.strip():
        return ()
    names: set[str] = set()
    for item in inner.split(","):
        item = item.strip()
        if not _NAME.fullmatch(item):
            raise RequirementError(f"invalid extra {item!r} in {text!r}")
        names.add(normalize_name(item))
    return tuple(sorted(names))


def _string_list(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise RequirementError(f"{where} must be a list of strings")
    return value


def list_pyproject_dependencies(root: Path) -> list[DependencyEntry]:
    """List every dependency declared in ``root/pyproject.toml``.

    Entries from ``project.dependencies`` come first (``group`` is ``None``),
    followed by each ``project.optional-dependencies`` group in document
    order.  A missing ``[project]`` table or missing keys give an empty list.
    A malformed TOML file raises :class:`tomllib.TOMLDecodeError`; malformed
    entries raise :class:`RequirementError` naming the location.
    """
    with (Path(root) / PYPROJECT).open("rb") as handle:
        data = tomllib.load(handle)
    project = data.get("project", {})
    if not isinstance(project, dict):
        raise RequirementError("[project] must be a table")

    entries: list[DependencyEntry] = []
    runtime = _string_list(project.get("dependencies", []), "project.dependencies")
    for text in runtime:
        entries.append(DependencyEntry(None, _parse_located(text, "project.dependencies")))

    optional = project.get("optional-dependencies", {})
    if not isinstance(optional, dict):
        raise RequirementError("project.optional-dependencies must be a table")
    for group, values in optional.items():
        where = f"project.optional-dependencies.{group}"
        for text in _string_list(values, where):
            entries.append(DependencyEntry(group, _parse_located(text, where)))
    return entries


def _parse_located(text: str, where: str) -> Requirement:
    try:
        return parse_requirement(text)
    except RequirementError as exc:
        raise RequirementError(f"{where}: {exc}") from exc
