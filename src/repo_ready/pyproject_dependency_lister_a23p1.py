"""Parse PEP 508 dependency strings.

``parse_requirement`` returns a frozen :class:`Requirement` with the normalized
package name, sorted extras, sorted version specifiers, an optional direct
reference URL and an optional environment marker.  Anything that is not
positively recognised raises :class:`InvalidRequirementError`.  Only the Python
standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "InvalidRequirementError",
    "Requirement",
    "normalize_name",
    "parse_requirement",
    "parse_requirements",
]

_NAME = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_NAME_RE = re.compile(rf"^{_NAME}$")
_HEAD_RE = re.compile(rf"^({_NAME})\s*(.*)$", re.DOTALL)
_EXTRA_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_VERSION = r"[A-Za-z0-9][A-Za-z0-9.+!_*-]*"
_SPEC_RE = re.compile(rf"^(~=|===|==|!=|<=|>=|<|>)\s*({_VERSION})$")
_MARKER_VARS = frozenset(
    {
        "os_name",
        "sys_platform",
        "platform_machine",
        "platform_python_implementation",
        "platform_release",
        "platform_system",
        "platform_version",
        "python_version",
        "python_full_version",
        "implementation_name",
        "implementation_version",
        "extra",
    }
)
_MARKER_TOKEN = re.compile(
    r"""\s*(?:(?P<str>"[^"]*"|'[^']*')|(?P<op>===|==|!=|~=|<=|>=|<|>)|(?P<paren>[()])|(?P<word>[A-Za-z_][A-Za-z0-9_.]*))"""
)


class InvalidRequirementError(ValueError):
    """Raised when a dependency string is not a valid PEP 508 requirement."""


@dataclass(frozen=True)
class Requirement:
    name: str
    extras: tuple[str, ...] = ()
    specifiers: tuple[str, ...] = ()
    url: str | None = None
    marker: str | None = None


def normalize_name(name: str) -> str:
    """Normalize a package name per PEP 503."""
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise InvalidRequirementError(f"invalid package name: {name!r}")
    return re.sub(r"[-_.]+", "-", name).lower()


def _tokenize_marker(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while text[pos:].strip():
        m = _MARKER_TOKEN.match(text, pos)
        if not m:
            raise InvalidRequirementError(f"invalid marker: {text.strip()!r}")
        kind = m.lastgroup or ""
        tokens.append((kind, m.group(kind)))
        pos = m.end()
    return tokens


def _validate_marker(text: str) -> str:
    tokens = _tokenize_marker(text)
    if not tokens:
        raise InvalidRequirementError("empty environment marker")
    pos = 0

    def fail() -> InvalidRequirementError:
        return InvalidRequirementError(f"invalid marker: {text.strip()!r}")

    def value() -> None:
        nonlocal pos
        if pos >= len(tokens):
            raise fail()
        kind, tok = tokens[pos]
        if kind == "str" or (kind == "word" and tok in _MARKER_VARS):
            pos += 1
            return
        raise fail()

    def operator() -> None:
        nonlocal pos
        if pos >= len(tokens):
            raise fail()
        kind, tok = tokens[pos]
        if kind == "op" or (kind == "word" and tok == "in"):
            pos += 1
        elif kind == "word" and tok == "not" and pos + 1 < len(tokens) and tokens[pos + 1] == ("word", "in"):
            pos += 2
        else:
            raise fail()

    def expr() -> None:
        nonlocal pos
        term()
        while pos < len(tokens) and tokens[pos][0] == "word" and tokens[pos][1] in ("and", "or"):
            pos += 1
            term()

    def term() -> None:
        nonlocal pos
        if pos < len(tokens) and tokens[pos] == ("paren", "("):
            pos += 1
            expr()
            if pos >= len(tokens) or tokens[pos] != ("paren", ")"):
                raise fail()
            pos += 1
        else:
            value()
            operator()
            value()

    expr()
    if pos != len(tokens):
        raise fail()
    return " ".join(text.split())


def _parse_specifiers(text: str) -> tuple[str, ...]:
    text = text.strip()
    if text.startswith("(") or text.endswith(")"):
        if not (text.startswith("(") and text.endswith(")")):
            raise InvalidRequirementError(f"unbalanced parentheses in specifier: {text!r}")
        text = text[1:-1].strip()
        if not text:
            raise InvalidRequirementError("empty specifier parentheses")
    if not text:
        return ()
    found: set[str] = set()
    for part in text.split(","):
        m = _SPEC_RE.match(part.strip())
        if not m:
            raise InvalidRequirementError(f"invalid version specifier: {part.strip()!r}")
        op, ver = m.groups()
        if "*" in ver and (op not in ("==", "!=") or not ver.endswith(".*") or "*" in ver[:-2]):
            raise InvalidRequirementError(f"invalid wildcard in specifier: {part.strip()!r}")
        found.add(f"{op}{ver}")
    return tuple(sorted(found))


def parse_requirement(text: str) -> Requirement:
    """Parse one PEP 508 dependency string."""
    if not isinstance(text, str):
        raise InvalidRequirementError(f"requirement must be a string, got {type(text).__name__}")
    raw = text.strip()
    if not raw:
        raise InvalidRequirementError("empty requirement")
    m = _HEAD_RE.match(raw)
    if not m:
        raise InvalidRequirementError(f"invalid requirement: {raw!r}")
    name = normalize_name(m.group(1))
    rest = m.group(2)

    extras: tuple[str, ...] = ()
    if rest.startswith("["):
        end = rest.find("]")
        if end < 0:
            raise InvalidRequirementError(f"unterminated extras: {raw!r}")
        items = [e.strip() for e in rest[1:end].split(",")]
        if items == [""]:
            items = []
        for item in items:
            if not _EXTRA_RE.match(item):
                raise InvalidRequirementError(f"invalid extra: {item!r}")
        extras = tuple(sorted({re.sub(r"[-_.]+", "-", e).lower() for e in items}))
        rest = rest[end + 1 :].lstrip()

    url: str | None = None
    marker: str | None = None
    specifiers: tuple[str, ...] = ()
    if rest.startswith("@"):
        body = rest[1:]
        m2 = re.search(r"\s;", body)
        if m2:
            url_text, marker_text = body[: m2.start()], body[m2.end() :]
            marker = _validate_marker(marker_text)
        else:
            url_text = body
        url = url_text.strip()
        if not url or re.search(r"\s", url) or not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:[^\s]+$", url):
            raise InvalidRequirementError(f"invalid direct reference URL: {url!r}")
    else:
        spec_text, sep, marker_text = rest.partition(";")
        if sep:
            marker = _validate_marker(marker_text)
        specifiers = _parse_specifiers(spec_text)
    return Requirement(name=name, extras=extras, specifiers=specifiers, url=url, marker=marker)


def parse_requirements(items: list[str]) -> list[Requirement]:
    """Parse several requirement strings, preserving input order."""
    return [parse_requirement(i) for i in items]
