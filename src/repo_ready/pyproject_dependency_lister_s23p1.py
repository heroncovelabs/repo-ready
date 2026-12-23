"""Parse PEP 508 dependency strings and list the dependencies of a pyproject.

``parse_requirement(text)`` parses one PEP 508 dependency specification such
as ``Requests[Security, socks] >= 2.8.1, < 3 ; python_version < "3.12"`` into
a :class:`Requirement`.  ``list_dependencies(entries)`` parses many and
``list_pyproject_dependencies(pyproject)`` reads the ``[project]`` table of an
already-parsed ``pyproject.toml`` (for example the output of
:func:`tomllib.loads`).  Nothing is read from disk, imported or executed.

Normalization
-------------
- Package names and extras are normalized as PEP 503 / PEP 685 require:
  lower-cased with every run of ``-``, ``_`` and ``.`` collapsed to ``-``.
  The name as written is kept in :attr:`Requirement.name`.
- Extras are de-duplicated and sorted.
- Version specifiers are ``(operator, version)`` pairs, de-duplicated and
  sorted, so ``>=1,<2`` and ``< 2 , >= 1`` parse to the same requirement.
- Environment markers are re-rendered with single spaces, double-quoted
  strings and their original parentheses, e.g. ``os_name == "nt" and
  (python_version < "3.12" or extra == "test")``.

Listings are sorted by normalized name and then canonical text, so the output
never depends on input order.

Errors
------
``TypeError`` for a requirement that is not a string, an iterable of
requirements given as a bare string, or a wrongly typed pyproject table.
:class:`InvalidRequirementError` (a ``ValueError``) for text that is not a
valid PEP 508 specification; its message names the offending column.
``ValueError`` for an invalid or duplicate optional-dependency group name.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "InvalidRequirementError",
    "MARKER_VARIABLES",
    "PyprojectDependencies",
    "Requirement",
    "list_dependencies",
    "list_pyproject_dependencies",
    "normalize_name",
    "parse_requirement",
]

_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_FULL_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?\Z")
_SEPARATOR_RE = re.compile(r"[-_.]+")
_WHITESPACE_RE = re.compile(r"[ \t]*")
_VERSION_OPERATOR_RE = re.compile(r"===|==|!=|~=|<=|>=|<|>")
_VERSION_RE = re.compile(r"[A-Za-z0-9_.*+!-]+")
_ARBITRARY_VERSION_RE = re.compile(r"[^\s,;)]+")
_URL_RE = re.compile(r"[^ \t]+")
_URL_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")
_MARKER_OPERATOR_RE = re.compile(
    r"===|==|!=|~=|<=|>=|<|>|(?:not[ \t]+in|in)(?![A-Za-z0-9_])"
)
_MARKER_VARIABLE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MARKER_STRING_RE = re.compile(r"'([^']*)'|\"([^\"]*)\"")
_AND_RE = re.compile(r"and(?![A-Za-z0-9_])")
_OR_RE = re.compile(r"or(?![A-Za-z0-9_])")

#: Environment marker variables defined by PEP 508.
MARKER_VARIABLES = frozenset(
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


class InvalidRequirementError(ValueError):
    """Raised when a dependency string is not a valid PEP 508 specification."""


@dataclass(frozen=True)
class Requirement:
    """One parsed PEP 508 dependency specification.

    ``specifiers`` holds sorted ``(operator, version)`` pairs and is empty for
    an unconstrained or URL requirement.  ``url`` is set only for direct
    references (``name @ url``) and ``marker`` only when a marker is present.
    """

    name: str
    normalized_name: str
    extras: tuple[str, ...] = ()
    specifiers: tuple[tuple[str, str], ...] = ()
    url: str | None = None
    marker: str | None = None

    @property
    def specifier(self) -> str:
        """The version specifiers joined as ``">=1,<2"`` (``""`` when none)."""
        return ",".join(operator + version for operator, version in self.specifiers)

    def __str__(self) -> str:
        """Return the canonical PEP 508 text of the requirement."""
        text = self.normalized_name
        if self.extras:
            text += "[" + ",".join(self.extras) + "]"
        if self.url is not None:
            text += " @ " + self.url
            if self.marker is not None:
                text += " "
        else:
            text += self.specifier
        if self.marker is not None:
            text += "; " + self.marker
        return text

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the requirement."""
        return {
            "name": self.name,
            "normalized_name": self.normalized_name,
            "extras": list(self.extras),
            "specifiers": [[operator, version] for operator, version in self.specifiers],
            "url": self.url,
            "marker": self.marker,
            "requirement": str(self),
        }


@dataclass(frozen=True)
class PyprojectDependencies:
    """Parsed ``[project]`` dependencies of a pyproject.

    ``optional_dependencies`` maps normalized group names, in sorted order, to
    the sorted requirements of each group.  It is excluded from the hash.
    """

    dependencies: tuple[Requirement, ...]
    optional_dependencies: dict[str, tuple[Requirement, ...]] = field(hash=False)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready, deterministically ordered view of the listing."""
        return {
            "dependencies": [str(requirement) for requirement in self.dependencies],
            "optional_dependencies": {
                group: [str(requirement) for requirement in requirements]
                for group, requirements in self.optional_dependencies.items()
            },
        }


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a package or extra name."""
    if not isinstance(name, str):
        raise TypeError(f"name must be a string, got {type(name).__name__}")
    if not _FULL_NAME_RE.match(name):
        raise ValueError("name is not a valid PEP 508 name")
    return _SEPARATOR_RE.sub("-", name).lower()


def parse_requirement(text: str) -> Requirement:
    """Parse one PEP 508 dependency specification.

    Raises ``TypeError`` when ``text`` is not a string and
    :class:`InvalidRequirementError` when it is not valid PEP 508.
    """
    if not isinstance(text, str):
        raise TypeError(f"requirement must be a string, got {type(text).__name__}")
    cursor = _Cursor(text)
    cursor.skip_whitespace()
    if cursor.at_end():
        raise InvalidRequirementError("requirement must not be blank")
    name = cursor.match(_NAME_RE)
    if name is None:
        raise cursor.error("expected a package name")
    cursor.skip_whitespace()
    extras = _parse_extras(cursor) if cursor.peek("[") else ()
    cursor.skip_whitespace()
    url: str | None = None
    specifiers: tuple[tuple[str, str], ...] = ()
    if cursor.take("@"):
        url = _parse_url(cursor)
    else:
        specifiers = _parse_specifiers(cursor)
    cursor.skip_whitespace()
    marker: str | None = None
    if cursor.take(";"):
        marker = _parse_marker(cursor)
    if not cursor.at_end():
        raise cursor.error("unexpected text")
    return Requirement(
        name=name,
        normalized_name=normalize_name(name),
        extras=extras,
        specifiers=specifiers,
        url=url,
        marker=marker,
    )


def list_dependencies(requirements: Iterable[str]) -> tuple[Requirement, ...]:
    """Parse every requirement and return them sorted by name and canonical text."""
    if isinstance(requirements, (str, bytes, bytearray)):
        raise TypeError("requirements must be an iterable of strings, not a string")
    if not isinstance(requirements, Iterable):
        raise TypeError("requirements must be an iterable of strings")
    parsed = [parse_requirement(text) for text in requirements]
    return tuple(sorted(parsed, key=lambda req: (req.normalized_name, str(req))))


def list_pyproject_dependencies(pyproject: Mapping[str, object]) -> PyprojectDependencies:
    """List ``project.dependencies`` and ``project.optional-dependencies``.

    ``pyproject`` is the parsed document as a mapping; a missing ``[project]``
    table or missing keys yield empty listings.
    """
    if not isinstance(pyproject, Mapping):
        raise TypeError("pyproject must be a mapping")
    project = pyproject.get("project", {})
    if not isinstance(project, Mapping):
        raise TypeError("project table must be a mapping")
    dependencies = _requirement_list(project.get("dependencies", []), "dependencies")
    groups = project.get("optional-dependencies", {})
    if not isinstance(groups, Mapping):
        raise TypeError("optional-dependencies must be a mapping of group names to lists")
    optional: dict[str, tuple[Requirement, ...]] = {}
    for group, entries in groups.items():
        if not isinstance(group, str):
            raise TypeError(f"group name must be a string, got {type(group).__name__}")
        normalized = normalize_name(group)
        if normalized in optional:
            raise ValueError(f"duplicate optional-dependency group: {normalized}")
        optional[normalized] = _requirement_list(entries, "optional-dependencies group")
    return PyprojectDependencies(
        dependencies=dependencies,
        optional_dependencies={group: optional[group] for group in sorted(optional)},
    )


def _requirement_list(entries: object, what: str) -> tuple[Requirement, ...]:
    """Parse a TOML array of requirement strings, rejecting other shapes."""
    if not isinstance(entries, (list, tuple)):
        raise TypeError(f"{what} must be a list of requirement strings")
    return list_dependencies(entries)


class _Cursor:
    """A read position over a requirement string."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.position = 0

    def at_end(self) -> bool:
        return self.position >= len(self.text)

    def skip_whitespace(self) -> None:
        self.match(_WHITESPACE_RE)

    def peek(self, literal: str) -> bool:
        return self.text.startswith(literal, self.position)

    def take(self, literal: str) -> bool:
        """Consume ``literal`` when it comes next."""
        if self.peek(literal):
            self.position += len(literal)
            return True
        return False

    def match(self, pattern: re.Pattern[str]) -> str | None:
        """Consume and return a non-empty match of ``pattern``, else ``None``."""
        found = pattern.match(self.text, self.position)
        if found is None or not found.group():
            return None
        self.position = found.end()
        return found.group()

    def error(self, message: str) -> InvalidRequirementError:
        return InvalidRequirementError(
            f"{message} at column {self.position + 1} of {self.text!r}"
        )


def _parse_extras(cursor: _Cursor) -> tuple[str, ...]:
    """Parse ``[extra, ...]`` into sorted, de-duplicated normalized extras."""
    cursor.take("[")
    cursor.skip_whitespace()
    extras: set[str] = set()
    if cursor.take("]"):
        return ()
    while True:
        extra = cursor.match(_NAME_RE)
        if extra is None:
            raise cursor.error("expected an extra name")
        extras.add(normalize_name(extra))
        cursor.skip_whitespace()
        if cursor.take("]"):
            return tuple(sorted(extras))
        if not cursor.take(","):
            raise cursor.error("expected ',' or ']' in extras")
        cursor.skip_whitespace()


def _parse_url(cursor: _Cursor) -> str:
    """Parse the URL of a direct reference; a marker must follow whitespace."""
    cursor.skip_whitespace()
    url = cursor.match(_URL_RE)
    if url is None:
        raise cursor.error("expected a URL after '@'")
    if not _URL_SCHEME_RE.match(url):
        raise cursor.error("URL must start with a scheme")
    return url


def _parse_specifiers(cursor: _Cursor) -> tuple[tuple[str, str], ...]:
    """Parse optional, optionally parenthesized, comma-separated specifiers."""
    parenthesized = cursor.take("(")
    cursor.skip_whitespace()
    specifiers: set[tuple[str, str]] = set()
    if _VERSION_OPERATOR_RE.match(cursor.text, cursor.position):
        while True:
            specifiers.add(_parse_specifier(cursor))
            cursor.skip_whitespace()
            if not cursor.take(","):
                break
            cursor.skip_whitespace()
    if parenthesized:
        if not specifiers:
            raise cursor.error("expected a version specifier")
        if not cursor.take(")"):
            raise cursor.error("expected ')'")
    return tuple(sorted(specifiers))


def _parse_specifier(cursor: _Cursor) -> tuple[str, str]:
    """Parse one ``operator version`` pair."""
    operator = cursor.match(_VERSION_OPERATOR_RE)
    if operator is None:
        raise cursor.error("expected a version operator")
    cursor.skip_whitespace()
    start = cursor.position
    pattern = _ARBITRARY_VERSION_RE if operator == "===" else _VERSION_RE
    version = cursor.match(pattern)
    if version is None:
        raise cursor.error("expected a version")
    if "*" in version and (
        operator not in ("==", "!=") or not version.endswith(".*") or "*" in version[:-1]
    ):
        cursor.position = start
        raise cursor.error("wildcard versions must end in '.*' and use '==' or '!='")
    return operator, version


def _parse_marker(cursor: _Cursor) -> str:
    """Parse the environment marker after ';' and return its normalized text."""
    cursor.skip_whitespace()
    if cursor.at_end():
        raise cursor.error("expected an environment marker")
    marker = _parse_marker_or(cursor)
    cursor.skip_whitespace()
    return marker


def _parse_marker_or(cursor: _Cursor) -> str:
    parts = [_parse_marker_and(cursor)]
    while True:
        cursor.skip_whitespace()
        if cursor.match(_OR_RE) is None:
            return " or ".join(parts)
        parts.append(_parse_marker_and(cursor))


def _parse_marker_and(cursor: _Cursor) -> str:
    parts = [_parse_marker_atom(cursor)]
    while True:
        cursor.skip_whitespace()
        if cursor.match(_AND_RE) is None:
            return " and ".join(parts)
        parts.append(_parse_marker_atom(cursor))


def _parse_marker_atom(cursor: _Cursor) -> str:
    """Parse a parenthesized marker or a single comparison."""
    cursor.skip_whitespace()
    if cursor.take("("):
        inner = _parse_marker_or(cursor)
        cursor.skip_whitespace()
        if not cursor.take(")"):
            raise cursor.error("expected ')' in marker")
        return f"({inner})"
    left = _parse_marker_value(cursor)
    cursor.skip_whitespace()
    operator = cursor.match(_MARKER_OPERATOR_RE)
    if operator is None:
        raise cursor.error("expected a marker operator")
    cursor.skip_whitespace()
    right = _parse_marker_value(cursor)
    return f"{left} {' '.join(operator.split())} {right}"


def _parse_marker_value(cursor: _Cursor) -> str:
    """Parse a marker variable or quoted string and return its rendered form."""
    start = cursor.position
    quoted = _MARKER_STRING_RE.match(cursor.text, cursor.position)
    if quoted is not None:
        cursor.position = quoted.end()
        value = quoted.group(1) if quoted.group(1) is not None else quoted.group(2)
        return f"'{value}'" if '"' in value else f'"{value}"'
    variable = cursor.match(_MARKER_VARIABLE_RE)
    if variable is None:
        raise cursor.error("expected a marker variable or quoted string")
    if variable not in MARKER_VARIABLES:
        cursor.position = start
        raise cursor.error("unknown marker variable")
    return variable
