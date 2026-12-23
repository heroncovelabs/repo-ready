"""Parse PEP 508 dependency strings into normalized records.

Pure standard library.  :func:`parse_requirement` turns ``"Foo_Bar[b,A]>=1,<2; python_version<'3.12'"``
into a :class:`Requirement` with a PEP 503 normalized name, sorted
deduplicated normalized extras, sorted version specifiers, an optional direct
URL and the environment marker text.  Invalid input raises
:class:`DependencyParseError` (a ``ValueError``).  :func:`list_dependencies`
parses many strings and returns them in deterministic order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "DependencyParseError",
    "Requirement",
    "list_dependencies",
    "normalize_name",
    "parse_requirement",
]

_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
_SPEC_RE = re.compile(
    r"(~=|===|==|!=|<=|>=|<|>)\s*([A-Za-z0-9][A-Za-z0-9.*+!_-]*)"
)
_MARKER_TOKEN_RE = re.compile(
    r"""\s*(?:
        (?P<str>'[^']*'|"[^"]*")
      | (?P<op>===|==|!=|~=|<=|>=|<|>)
      | (?P<word>[A-Za-z_][A-Za-z0-9_.]*)
      | (?P<lp>\()
      | (?P<rp>\))
    )""",
    re.VERBOSE,
)
_MARKER_VARS = frozenset(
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
    }
)


class DependencyParseError(ValueError):
    """Raised when a dependency string is not a valid PEP 508 requirement."""


@dataclass(frozen=True)
class Requirement:
    """A parsed requirement."""

    name: str
    extras: tuple[str, ...] = ()
    specifiers: tuple[str, ...] = ()
    url: str | None = None
    marker: str | None = None


def normalize_name(name: str) -> str:
    """Return the PEP 503 normalized form of a project name or extra."""
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise DependencyParseError(f"invalid name: {name!r}")
    return re.sub(r"[-_.]+", "-", name).lower()


def _tokenize_marker(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        if text[pos:].strip() == "":
            break
        m = _MARKER_TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            raise DependencyParseError(f"invalid marker near {text[pos:].strip()!r}")
        tokens.append((m.lastgroup or "", m.group(m.lastgroup or "").strip()))
        pos = m.end()
    return tokens


def _validate_marker(text: str) -> None:
    tokens = _tokenize_marker(text)
    idx = 0

    def peek() -> tuple[str, str] | None:
        return tokens[idx] if idx < len(tokens) else None

    def operand() -> None:
        nonlocal idx
        tok = peek()
        if tok is None:
            raise DependencyParseError("incomplete marker")
        kind, val = tok
        if kind == "str" or (kind == "word" and val in _MARKER_VARS):
            idx += 1
            return
        raise DependencyParseError(f"invalid marker operand: {val!r}")

    def comparison_op() -> None:
        nonlocal idx
        tok = peek()
        if tok is None:
            raise DependencyParseError("incomplete marker")
        kind, val = tok
        if kind == "op":
            idx += 1
        elif kind == "word" and val == "in":
            idx += 1
        elif kind == "word" and val == "not":
            idx += 1
            nxt = peek()
            if nxt != ("word", "in"):
                raise DependencyParseError("expected 'in' after 'not'")
            idx += 1
        else:
            raise DependencyParseError(f"invalid marker operator: {val!r}")

    def atom() -> None:
        nonlocal idx
        tok = peek()
        if tok is not None and tok[0] == "lp":
            idx += 1
            expr()
            if peek() is None or peek()[0] != "rp":  # type: ignore[index]
                raise DependencyParseError("unbalanced parentheses in marker")
            idx += 1
            return
        operand()
        comparison_op()
        operand()

    def expr() -> None:
        nonlocal idx
        atom()
        while True:
            tok = peek()
            if tok is not None and tok[0] == "word" and tok[1] in ("and", "or"):
                idx += 1
                atom()
            else:
                return

    if not tokens:
        raise DependencyParseError("empty marker")
    expr()
    if idx != len(tokens):
        raise DependencyParseError("unexpected trailing marker content")


def parse_requirement(text: str) -> Requirement:
    """Parse one PEP 508 requirement string."""
    if not isinstance(text, str):
        raise DependencyParseError(f"requirement must be a string, got {type(text).__name__}")
    s = text.strip()
    if not s:
        raise DependencyParseError("empty requirement")

    m = _NAME_RE.match(s)
    if not m:
        raise DependencyParseError(f"invalid requirement: {text!r}")
    name = normalize_name(m.group(0))
    rest = s[m.end():].lstrip()

    extras: list[str] = []
    if rest.startswith("["):
        end = rest.find("]")
        if end < 0:
            raise DependencyParseError(f"unterminated extras in {text!r}")
        inner = rest[1:end].strip()
        if inner:
            for part in inner.split(","):
                part = part.strip()
                if not part:
                    raise DependencyParseError(f"empty extra in {text!r}")
                extras.append(normalize_name(part))
        rest = rest[end + 1:].lstrip()

    url: str | None = None
    marker: str | None = None
    specs: list[str] = []

    if rest.startswith("@"):
        body = rest[1:]
        mm = re.search(r"\s;", body)
        if mm:
            url_text, marker_text = body[: mm.start()], body[mm.end():]
        else:
            url_text, marker_text = body, None
        url = url_text.strip()
        if not url or re.search(r"\s", url) or not re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", url):
            raise DependencyParseError(f"invalid URL in {text!r}")
        rest = ""
    else:
        spec_text, sep, marker_text_raw = rest.partition(";")
        marker_text = marker_text_raw if sep else None
        spec_text = spec_text.strip()
        if spec_text.startswith("(") and spec_text.endswith(")"):
            spec_text = spec_text[1:-1].strip()
            if not spec_text:
                raise DependencyParseError(f"empty version specifier in {text!r}")
        if spec_text:
            for part in spec_text.split(","):
                sm = _SPEC_RE.fullmatch(part.strip())
                if not sm:
                    raise DependencyParseError(f"invalid version specifier {part.strip()!r} in {text!r}")
                specs.append(sm.group(1) + sm.group(2))

    if marker_text is not None:
        marker_text = marker_text.strip()
        _validate_marker(marker_text)
        marker = re.sub(r"\s+(?=(?:[^'\"]*['\"][^'\"]*['\"])*[^'\"]*$)", " ", marker_text)

    return Requirement(
        name=name,
        extras=tuple(sorted(set(extras))),
        specifiers=tuple(sorted(set(specs))),
        url=url,
        marker=marker,
    )


def list_dependencies(items: Iterable[str]) -> list[Requirement]:
    """Parse many requirement strings; result is sorted and deduplicated."""
    if isinstance(items, (str, bytes)):
        raise DependencyParseError("expected an iterable of requirement strings")
    parsed = {parse_requirement(item) for item in items}
    return sorted(
        parsed,
        key=lambda r: (r.name, r.extras, r.specifiers, r.url or "", r.marker or ""),
    )
