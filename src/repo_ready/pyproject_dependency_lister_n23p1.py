"""Parse PEP 508 dependency strings and list a ``pyproject.toml``'s dependencies.

``parse_requirement`` splits one PEP 508 string into a :class:`Requirement`:

- ``name`` normalized per PEP 503 (lowercase, runs of ``-``, ``_`` and ``.``
  collapsed to a single ``-``);
- ``extras`` normalized the same way, de-duplicated and sorted;
- ``specifiers`` as ``operator + version`` strings with whitespace removed,
  in the order they were written (parentheses around them are accepted);
- ``url`` for direct references (``name @ url``), otherwise ``None``;
- ``marker`` with surrounding whitespace stripped, otherwise ``None``.

``list_pyproject_dependencies`` reads ``pyproject.toml`` text with
:mod:`tomllib` and parses ``project.dependencies`` (group ``""``) followed by
every ``project.optional-dependencies`` group in sorted normalized-name order.

Malformed input raises :class:`RequirementError` (a :class:`ValueError`);
non-string input raises :class:`TypeError`.  Only the standard library is used.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from typing import Any

__all__ = [
    "Requirement",
    "RequirementError",
    "list_pyproject_dependencies",
    "normalize_name",
    "parse_requirement",
]

_NAME = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_NAME_RE = re.compile(rf"^{_NAME}$")
_HEAD_RE = re.compile(rf"^\s*({_NAME})\s*(?:\[([^\]]*)\])?\s*(.*)$", re.DOTALL)
_SPECIFIER_RE = re.compile(r"^\s*(~=|===|==|!=|<=|>=|<|>)\s*([A-Za-z0-9_.*+!-]+)\s*$")
_ARBITRARY_RE = re.compile(r"^\s*===\s*(\S+)\s*$")
# PEP 508 requires whitespace between a URL and the ``;`` starting a marker.
_URL_RE = re.compile(r"^@\s*(\S+)(?:\s+;(.*)|\s*)$", re.DOTALL)
_SEPARATORS_RE = re.compile(r"[-_.]+")


class RequirementError(ValueError):
    """Raised when a dependency string or pyproject document is malformed."""


@dataclass(frozen=True)
class Requirement:
    """A parsed PEP 508 dependency."""

    name: str
    extras: tuple[str, ...] = ()
    specifiers: tuple[str, ...] = ()
    url: str | None = None
    marker: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation with a fixed key order."""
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
    if not _NAME_RE.match(stripped):
        raise RequirementError(f"invalid name: {name!r}")
    return _SEPARATORS_RE.sub("-", stripped).lower()


def parse_requirement(text: str) -> Requirement:
    """Parse one PEP 508 dependency string."""
    if not isinstance(text, str):
        raise TypeError(f"requirement must be a str, got {type(text).__name__}")
    if not text.strip():
        raise RequirementError("requirement is empty")
    head = _HEAD_RE.match(text)
    if head is None:
        raise RequirementError(f"invalid requirement name in {text!r}")
    name = normalize_name(head.group(1))
    extras = _parse_extras(head.group(2), text)
    rest = head.group(3)

    url: str | None = None
    if rest.startswith("@"):
        url_match = _URL_RE.match(rest)
        if url_match is None:
            raise RequirementError(f"invalid direct reference in {text!r}")
        url = url_match.group(1)
        specifiers: tuple[str, ...] = ()
        marker_text = url_match.group(2)
    else:
        spec_text, sep, marker_part = rest.partition(";")
        specifiers = _parse_specifiers(spec_text, text)
        marker_text = marker_part if sep else None

    marker = _parse_marker(marker_text, text) if marker_text is not None else None
    return Requirement(name=name, extras=extras, specifiers=specifiers, url=url, marker=marker)


def list_pyproject_dependencies(toml_text: str) -> list[dict[str, Any]]:
    """Parse every dependency declared in ``pyproject.toml`` text.

    Each entry is ``Requirement.as_dict()`` with a leading ``group`` key: ``""``
    for ``project.dependencies`` or the normalized optional-dependency group.
    """
    if not isinstance(toml_text, str):
        raise TypeError(f"toml_text must be a str, got {type(toml_text).__name__}")
    try:
        document = tomllib.loads(toml_text)
    except tomllib.TOMLDecodeError as exc:
        raise RequirementError(f"invalid TOML: {exc}") from exc

    project = document.get("project", {})
    if not isinstance(project, dict):
        raise RequirementError("[project] must be a table")

    groups: list[tuple[str, Any]] = [("", project.get("dependencies", []))]
    optional = project.get("optional-dependencies", {})
    if not isinstance(optional, dict):
        raise RequirementError("project.optional-dependencies must be a table")
    normalized_groups: dict[str, Any] = {}
    for group, entries in optional.items():
        key = normalize_name(group)
        if key in normalized_groups:
            raise RequirementError(f"duplicate optional-dependencies group: {key!r}")
        normalized_groups[key] = entries
    groups.extend(sorted(normalized_groups.items()))

    listed: list[dict[str, Any]] = []
    for group, entries in groups:
        label = group or "dependencies"
        if not isinstance(entries, list):
            raise RequirementError(f"{label} must be a list of strings")
        for entry in entries:
            if not isinstance(entry, str):
                raise RequirementError(f"{label} entries must be strings, got {entry!r}")
            listed.append({"group": group, **parse_requirement(entry).as_dict()})
    return listed


def _parse_extras(raw: str | None, text: str) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return ()
    extras: set[str] = set()
    for part in raw.split(","):
        if not part.strip():
            raise RequirementError(f"empty extra in {text!r}")
        extras.add(normalize_name(part))
    return tuple(sorted(extras))


def _parse_specifiers(raw: str, text: str) -> tuple[str, ...]:
    body = raw.strip()
    if body.startswith("("):
        if not body.endswith(")"):
            raise RequirementError(f"unbalanced parentheses in {text!r}")
        body = body[1:-1].strip()
    if not body:
        return ()
    specifiers: list[str] = []
    for part in body.split(","):
        specifiers.append(_parse_specifier(part, text))
    return tuple(specifiers)


def _parse_specifier(part: str, text: str) -> str:
    arbitrary = _ARBITRARY_RE.match(part)
    if arbitrary is not None:
        return "===" + arbitrary.group(1)
    match = _SPECIFIER_RE.match(part)
    if match is None:
        raise RequirementError(f"invalid version specifier {part.strip()!r} in {text!r}")
    operator, version = match.groups()
    if "*" in version and (operator not in ("==", "!=") or not version.endswith(".*") or "*" in version[:-1]):
        raise RequirementError(f"invalid wildcard in {part.strip()!r} in {text!r}")
    if not version[0].isalnum():
        raise RequirementError(f"invalid version {version!r} in {text!r}")
    return operator + version


def _parse_marker(raw: str, text: str) -> str:
    marker = raw.strip()
    if not marker:
        raise RequirementError(f"empty environment marker in {text!r}")
    depth = 0
    quote: str | None = None
    for char in marker:
        if quote is not None:
            if char == quote:
                quote = None
        elif char in "'\"":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                break
    if quote is not None:
        raise RequirementError(f"unterminated string in marker of {text!r}")
    if depth != 0:
        raise RequirementError(f"unbalanced parentheses in marker of {text!r}")
    return marker
