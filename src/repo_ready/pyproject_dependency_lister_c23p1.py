"""Parse PEP 508 dependency strings into normalized, comparable records.

``parse_requirement`` turns one dependency string such as
``"Requests[socks] (>=2.0,<3) ; python_version >= '3.11'"`` into a frozen
:class:`Requirement` carrying the project name as written, its PEP 503
normalized name, sorted and normalized extras, the version specifiers in the
order written, an optional direct URL and the environment marker source.

``parse_requirements`` applies the same parser to every string of an iterable
and keeps the input order.  Parsing is purely lexical and uses only the
standard library; no network or environment lookups are involved.

Invalid input raises :class:`DependencyParseError` (a ``ValueError``); a
non-string argument raises ``TypeError``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "DependencyParseError",
    "Requirement",
    "Specifier",
    "normalize_name",
    "parse_requirement",
    "parse_requirements",
]


class DependencyParseError(ValueError):
    """Raised when a dependency string is not valid PEP 508 syntax."""


@dataclass(frozen=True)
class Specifier:
    """One version clause such as ``>=1.0`` or ``==1.*``."""

    operator: str
    version: str


@dataclass(frozen=True)
class Requirement:
    """A parsed PEP 508 dependency.

    - ``name``: project name exactly as written;
    - ``normalized_name``: PEP 503 normalized name (lowercase, runs of ``-_.``
      replaced by a single ``-``);
    - ``extras``: normalized extra names, sorted and de-duplicated;
    - ``specifiers``: version clauses in the order written;
    - ``url``: direct reference after ``@``, or ``None``;
    - ``marker``: environment marker source text, or ``None``.
    """

    name: str
    normalized_name: str
    extras: tuple[str, ...]
    specifiers: tuple[Specifier, ...]
    url: str | None
    marker: str | None


_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_VERSION = r"[A-Za-z0-9]+(?:[.+!_-][A-Za-z0-9]+)*"
_SPECIFIER_RE = re.compile(r"(~=|===|==|!=|<=|>=|<|>)\s*(" + _VERSION + r")(\.\*)?")
_WILDCARD_OPERATORS = frozenset({"==", "!="})

_MARKER_VARIABLES = frozenset(
    {
        "python_version",
        "python_full_version",
        "os_name",
        "sys_platform",
        "platform_release",
        "platform_system",
        "platform_version",
        "platform_machine",
        "platform_python_implementation",
        "implementation_name",
        "implementation_version",
        "extra",
        # Legacy dotted spellings still accepted by PEP 508 tooling.
        "os.name",
        "sys.platform",
        "platform.version",
        "platform.machine",
        "platform.python_implementation",
    }
)
_MARKER_TOKEN_RE = re.compile(
    r"""\s*(?:
        (?P<lp>\()
      | (?P<rp>\))
      | (?P<str>'[^']*'|"[^"]*")
      | (?P<op>===|==|!=|~=|>=|<=|<|>|not\s+in(?![A-Za-z0-9_.])|in(?![A-Za-z0-9_.]))
      | (?P<word>[A-Za-z_][A-Za-z0-9_.]*)
    )""",
    re.VERBOSE,
)


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a project or extra name."""
    if not isinstance(name, str):
        raise TypeError(f"name must be a str, not {type(name).__name__}")
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirement(text: str) -> Requirement:
    """Parse one PEP 508 dependency string into a :class:`Requirement`."""
    if not isinstance(text, str):
        raise TypeError(f"requirement must be a str, not {type(text).__name__}")
    source = text.strip()
    if not source:
        raise DependencyParseError("empty requirement string")

    body = source
    marker: str | None = None
    if ";" in source:
        index = source.index(";")
        body = source[:index].strip()
        marker = source[index + 1 :].strip()
        if not marker:
            raise DependencyParseError(f"empty environment marker in {text!r}")
        _validate_marker(marker)

    name_match = _NAME_RE.match(body)
    if name_match is None:
        raise DependencyParseError(f"invalid or missing project name in {text!r}")
    name = name_match.group(0)
    rest = body[name_match.end() :].strip()

    extras: tuple[str, ...] = ()
    if rest.startswith("["):
        end = rest.find("]")
        if end == -1:
            raise DependencyParseError(f"unterminated extras list in {text!r}")
        extras = _parse_extras(rest[1:end], text)
        rest = rest[end + 1 :].strip()

    url: str | None = None
    specifiers: tuple[Specifier, ...] = ()
    if rest.startswith("@"):
        url = rest[1:].strip()
        if not url or any(char.isspace() for char in url):
            raise DependencyParseError(f"invalid URL reference in {text!r}")
    elif rest.startswith("("):
        if not rest.endswith(")"):
            raise DependencyParseError(f"unterminated version specifier in {text!r}")
        specifiers = _parse_specifiers(rest[1:-1], text)
    elif rest:
        specifiers = _parse_specifiers(rest, text)

    return Requirement(
        name=name,
        normalized_name=normalize_name(name),
        extras=extras,
        specifiers=specifiers,
        url=url,
        marker=marker,
    )


def parse_requirements(items: Iterable[str]) -> list[Requirement]:
    """Parse every dependency string in ``items``, keeping their order."""
    if isinstance(items, str):
        raise TypeError("items must be an iterable of str, not a single str")
    return [parse_requirement(item) for item in items]


def _parse_extras(inner: str, text: str) -> tuple[str, ...]:
    if not inner.strip():
        return ()
    names: set[str] = set()
    for part in inner.split(","):
        extra = part.strip()
        if not _NAME_RE.fullmatch(extra):
            raise DependencyParseError(f"invalid extra {extra!r} in {text!r}")
        names.add(normalize_name(extra))
    return tuple(sorted(names))


def _parse_specifiers(clause_text: str, text: str) -> tuple[Specifier, ...]:
    if not clause_text.strip():
        return ()
    specifiers: list[Specifier] = []
    for part in clause_text.split(","):
        clause = part.strip()
        match = _SPECIFIER_RE.fullmatch(clause)
        if match is None:
            raise DependencyParseError(f"invalid version specifier {clause!r} in {text!r}")
        operator, version, wildcard = match.group(1), match.group(2), match.group(3)
        if wildcard is not None:
            if operator not in _WILDCARD_OPERATORS:
                raise DependencyParseError(
                    f"wildcard not allowed with {operator!r} in {text!r}"
                )
            version += wildcard
        specifiers.append(Specifier(operator=operator, version=version))
    return tuple(specifiers)


def _validate_marker(source: str) -> None:
    tokens = _tokenize_marker(source)
    end = _parse_or(tokens, 0, source)
    if end != len(tokens):
        raise DependencyParseError(f"unexpected token in environment marker {source!r}")


def _tokenize_marker(source: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while True:
        match = _MARKER_TOKEN_RE.match(source, pos)
        if match is None:
            if not source[pos:].strip():
                break
            raise DependencyParseError(f"invalid environment marker {source!r}")
        kind = match.lastgroup or ""
        value = match.group(kind)
        if kind == "op":
            value = " ".join(value.split())
        elif kind == "word":
            if value in ("and", "or"):
                kind = "bool"
            elif value in _MARKER_VARIABLES:
                kind = "var"
            else:
                raise DependencyParseError(f"unknown marker variable {value!r} in {source!r}")
        tokens.append((kind, value))
        pos = match.end()
    return tokens


def _parse_or(tokens: list[tuple[str, str]], pos: int, source: str) -> int:
    pos = _parse_and(tokens, pos, source)
    while pos < len(tokens) and tokens[pos] == ("bool", "or"):
        pos = _parse_and(tokens, pos + 1, source)
    return pos


def _parse_and(tokens: list[tuple[str, str]], pos: int, source: str) -> int:
    pos = _parse_atom(tokens, pos, source)
    while pos < len(tokens) and tokens[pos] == ("bool", "and"):
        pos = _parse_atom(tokens, pos + 1, source)
    return pos


def _parse_atom(tokens: list[tuple[str, str]], pos: int, source: str) -> int:
    if pos >= len(tokens):
        raise DependencyParseError(f"unexpected end of environment marker {source!r}")
    if tokens[pos][0] == "lp":
        pos = _parse_or(tokens, pos + 1, source)
        if pos >= len(tokens) or tokens[pos][0] != "rp":
            raise DependencyParseError(f"unbalanced parentheses in environment marker {source!r}")
        return pos + 1
    return _parse_comparison(tokens, pos, source)


def _parse_comparison(tokens: list[tuple[str, str]], pos: int, source: str) -> int:
    for expected in (("var", "str"), ("op",), ("var", "str")):
        if pos >= len(tokens) or tokens[pos][0] not in expected:
            raise DependencyParseError(f"malformed environment marker {source!r}")
        pos += 1
    return pos
