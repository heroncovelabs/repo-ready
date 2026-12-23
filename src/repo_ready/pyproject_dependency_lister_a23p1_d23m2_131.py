"""Parse PEP 508 dependency strings into normalized components."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = ["InvalidRequirementError", "Requirement", "parse_requirement", "list_dependencies"]


class InvalidRequirementError(ValueError):
    """Raised when a dependency string is not a valid PEP 508 requirement."""


@dataclass(frozen=True)
class Requirement:
    name: str
    extras: tuple[str, ...] = ()
    specifiers: tuple[str, ...] = ()
    url: str | None = None
    marker: str | None = None


_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_SPEC_RE = re.compile(r"(===|==|~=|!=|<=|>=|<|>)\s*([A-Za-z0-9*+!._-]+)")
_TOKEN_RE = re.compile(
    r"""\s*(?:(?P<paren>[()])|(?P<str>"[^"]*"|'[^']*')|(?P<op>===|==|~=|!=|<=|>=|<|>)"""
    r"""|(?P<word>[A-Za-z_][A-Za-z0-9_.]*))"""
)
_VARIABLES = frozenset(
    {
        "os_name", "sys_platform", "platform_machine", "platform_python_implementation",
        "platform_release", "platform_system", "platform_version", "python_version",
        "python_full_version", "implementation_name", "implementation_version", "extra",
    }
)


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _tokenize_marker(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        if text[pos:].strip() == "":
            break
        m = _TOKEN_RE.match(text, pos)
        if not m:
            raise InvalidRequirementError(f"invalid marker syntax: {text!r}")
        tokens.append(m.group().strip())
        pos = m.end()
    return tokens


def _validate_marker(text: str) -> str:
    tokens = _tokenize_marker(text)
    if not tokens:
        raise InvalidRequirementError("empty environment marker")
    idx = 0

    def operand() -> None:
        nonlocal idx
        if idx >= len(tokens):
            raise InvalidRequirementError(f"incomplete marker: {text!r}")
        tok = tokens[idx]
        if tok[0] in "\"'" or tok in _VARIABLES:
            idx += 1
            return
        raise InvalidRequirementError(f"invalid marker operand {tok!r}")

    def comparison_op() -> None:
        nonlocal idx
        if idx >= len(tokens):
            raise InvalidRequirementError(f"incomplete marker: {text!r}")
        tok = tokens[idx]
        if tok in ("===", "==", "~=", "!=", "<=", ">=", "<", ">", "in"):
            idx += 1
        elif tok == "not" and idx + 1 < len(tokens) and tokens[idx + 1] == "in":
            idx += 2
        else:
            raise InvalidRequirementError(f"invalid marker operator {tok!r}")

    def expr() -> None:
        nonlocal idx
        term()
        while idx < len(tokens) and tokens[idx] in ("and", "or"):
            idx += 1
            term()

    def term() -> None:
        nonlocal idx
        if idx < len(tokens) and tokens[idx] == "(":
            idx += 1
            expr()
            if idx >= len(tokens) or tokens[idx] != ")":
                raise InvalidRequirementError(f"unbalanced parentheses in marker: {text!r}")
            idx += 1
            return
        operand()
        comparison_op()
        operand()

    expr()
    if idx != len(tokens):
        raise InvalidRequirementError(f"unexpected token {tokens[idx]!r} in marker")
    return " ".join(tokens)


def _parse_specifiers(text: str) -> tuple[str, ...]:
    text = text.strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    if not text:
        return ()
    found: set[str] = set()
    for part in text.split(","):
        m = _SPEC_RE.fullmatch(part.strip())
        if not m:
            raise InvalidRequirementError(f"invalid version specifier: {part.strip()!r}")
        found.add(m.group(1) + m.group(2))
    return tuple(sorted(found))


def parse_requirement(text: str) -> Requirement:
    """Parse one PEP 508 requirement string."""
    if not isinstance(text, str):
        raise InvalidRequirementError("requirement must be a string")
    s = text.strip()
    if not s:
        raise InvalidRequirementError("empty requirement")
    m = _NAME_RE.match(s)
    if not m:
        raise InvalidRequirementError(f"invalid package name in {text!r}")
    name = normalize_name(m.group())
    rest = s[m.end():].lstrip()

    extras: tuple[str, ...] = ()
    if rest.startswith("["):
        end = rest.find("]")
        if end < 0:
            raise InvalidRequirementError(f"unterminated extras in {text!r}")
        inner = rest[1:end].strip()
        items: list[str] = []
        if inner:
            for item in inner.split(","):
                item = item.strip()
                if not _NAME_RE.fullmatch(item):
                    raise InvalidRequirementError(f"invalid extra {item!r} in {text!r}")
                items.append(normalize_name(item))
        extras = tuple(sorted(set(items)))
        rest = rest[end + 1:].lstrip()

    url: str | None = None
    marker: str | None = None
    if rest.startswith("@"):
        body = rest[1:]
        mm = re.search(r"\s;", body)
        url_part = body if mm is None else body[: mm.start()]
        marker_part = None if mm is None else body[mm.end():]
        url = url_part.strip()
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*:\S+", url):
            raise InvalidRequirementError(f"invalid URL in {text!r}")
        specs: tuple[str, ...] = ()
    else:
        spec_part, sep, marker_part = rest.partition(";")
        if not sep:
            marker_part = None
        specs = _parse_specifiers(spec_part)
    if marker_part is not None:
        marker = _validate_marker(marker_part)
    return Requirement(name=name, extras=extras, specifiers=specs, url=url, marker=marker)


def list_dependencies(items: Iterable[str]) -> list[Requirement]:
    """Parse many requirements; result sorted by (name, extras, specifiers, marker)."""
    parsed = [parse_requirement(i) for i in items]
    return sorted(parsed, key=lambda r: (r.name, r.extras, r.specifiers, r.url or "", r.marker or ""))
