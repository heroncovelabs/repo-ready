"""Deterministic ``.env.example`` versus runtime environment contract checker.

Pure standard library.  :func:`check_env_contract` parses the text of a
``.env.example`` file, reads the type annotations written in trailing comments
(``# type: int|bool|url|secret``), and validates a candidate runtime mapping
against the result.  It reports missing required keys, extra undocumented keys
and type mismatches.

Annotations
-----------
A documented variable may carry an inline annotation, e.g.::

    PORT=8080  # type: int
    DEBUG=false  # type: bool
    SITE=https://example.com  # type: url
    API_TOKEN=abc  # type: secret

Accepted type names are ``int`` (alias ``integer``), ``bool`` (alias
``boolean``), ``url`` and ``secret``.  Variables without an annotation are
typed ``str`` and are not type checked.  ``secret`` values are always masked.

Masking
-------
A variable is sensitive when its annotation is ``secret`` or its name contains
one of the words in :data:`SENSITIVE_MARKERS` (for example ``PASSWORD`` or
``TOKEN``).  Every diagnostic message and every ``masked_value`` field is
produced by :func:`mask_value`, so raw values of sensitive variables never
appear in output.  Non-sensitive values are shown only in the ``masked_value``
field of a finding and never in ``message``.

Results
-------
:class:`ContractCheckResult` holds sorted :class:`ContractIssue` records.  Issues
are ordered by kind in :data:`ISSUE_KINDS` order, then variable name, so the
output is deterministic.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "ISSUE_KINDS",
    "ANNOTATION_TYPES",
    "SENSITIVE_MARKERS",
    "ContractIssue",
    "ContractCheckResult",
    "EnvExampleEntry",
    "check_env_contract",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
]

MISSING_REQUIRED = "missing_required"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
ISSUE_KINDS: tuple[str, ...] = (MISSING_REQUIRED, EXTRA_KEY, TYPE_MISMATCH)

#: Canonical annotation type names mapped from every accepted spelling.
ANNOTATION_TYPES: dict[str, str] = {
    "int": "int",
    "integer": "int",
    "bool": "bool",
    "boolean": "bool",
    "url": "url",
    "secret": "secret",
}

#: Name fragments (split on ``_``) that mark a variable as sensitive.
SENSITIVE_MARKERS: frozenset[str] = frozenset(
    {"SECRET", "PASSWORD", "PASSWD", "TOKEN", "KEY", "CREDENTIAL", "PRIVATE"}
)

MASK = "********"

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*([A-Za-z]+)\s*$")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvExampleEntry:
    """One documented variable from a ``.env.example`` file.

    ``annotation`` is the canonical type (``int``, ``bool``, ``url``,
    ``secret``) or ``None`` when the line has no annotation.
    """

    name: str
    value: str
    annotation: str | None
    line: int

    @property
    def sensitive(self) -> bool:
        """Return ``True`` when the value must be masked."""
        return _is_sensitive(self.name, self.annotation)


@dataclass(frozen=True)
class ContractIssue:
    """One contract violation.

    ``message`` never contains a raw sensitive value; ``masked_value`` is the
    masked form of the candidate value (``None`` when there is no value).
    """

    kind: str
    variable: str
    message: str
    masked_value: str | None = None


@dataclass(frozen=True)
class ContractCheckResult:
    """Result of :func:`check_env_contract`."""

    issues: tuple[ContractIssue, ...]
    checked: int
    documented: int

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no issues."""
        return not self.issues


def _is_sensitive(name: str, annotation: str | None) -> bool:
    if annotation == "secret":
        return True
    parts = set(name.upper().split("_"))
    return bool(parts & SENSITIVE_MARKERS)


def mask_value(name: str, value: str | None, annotation: str | None = None) -> str | None:
    """Return ``value`` masked when ``name`` or ``annotation`` marks it sensitive.

    ``None`` stays ``None``.  Sensitive values become :data:`MASK`; other
    values are returned unchanged.
    """
    if value is None:
        return None
    if not isinstance(name, str):
        raise TypeError(f"name must be a string, got {type(name).__name__}")
    if _is_sensitive(name, annotation):
        return MASK
    return value


def _parse_value(raw: str) -> tuple[str | None, str | None]:
    """Split the right-hand side into ``(value, annotation)``.

    Returns ``(None, None)`` when a quote is unterminated or trailing text
    follows a closing quote.  ``annotation`` is the raw type word or ``None``.
    """
    text = raw.strip()
    annotation = None
    if text[:1] in ("'", '"'):
        end = text.find(text[0], 1)
        if end == -1:
            return None, None
        value = text[1:end]
        rest = text[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None, None
        match = _ANNOTATION_RE.search(rest)
        if match:
            annotation = match.group(1)
        return value, annotation
    match = _ANNOTATION_RE.search(text)
    if match:
        annotation = match.group(1)
        text = text[: match.start()]
    comment = re.search(r"\s#", text)
    if comment:
        text = text[: comment.start()]
    return text.strip(), annotation


def parse_env_example(text: str) -> tuple[EnvExampleEntry, ...]:
    """Parse ``.env.example`` text into entries, in file order.

    Blank lines and ``#`` comments are skipped.  Lines that are not
    ``KEY=VALUE`` assignments, unterminated quotes, unknown annotation words
    and duplicate keys raise :class:`ValueError` naming the line number.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example text must be a string, got {type(text).__name__}")
    entries: list[EnvExampleEntry] = []
    seen: dict[str, int] = {}
    for number, line in enumerate(text.removeprefix("\N{ZERO WIDTH NO-BREAK SPACE}").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {number} is not a KEY=VALUE assignment")
        name = match.group(1)
        value, annotation = _parse_value(match.group(2))
        if value is None:
            raise ValueError(f"line {number} has a malformed value")
        if annotation is not None:
            if annotation.lower() not in ANNOTATION_TYPES:
                raise ValueError(f"line {number} has unknown type annotation {annotation!r}")
            annotation = ANNOTATION_TYPES[annotation.lower()]
        if name in seen:
            raise ValueError(f"line {number} defines {name} again (first on line {seen[name]})")
        seen[name] = number
        entries.append(EnvExampleEntry(name, value, annotation, number))
    return tuple(entries)


def parse_env_example_file(path: str | os.PathLike[str]) -> tuple[EnvExampleEntry, ...]:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it.

    A missing or unreadable file raises :class:`OSError`; a non-path argument
    raises :class:`TypeError`.  Parsing errors follow :func:`parse_env_example`.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like, got {type(path).__name__}")
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches(value: str, annotation: str | None) -> bool:
    if annotation == "int":
        return bool(_INT_RE.fullmatch(value))
    if annotation == "bool":
        return value.lower() in _BOOL_VALUES
    if annotation == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def _type_label(annotation: str | None) -> str:
    return annotation if annotation is not None else "str"


def check_env_contract(env_example_text: str, candidate: Mapping[str, str]) -> ContractCheckResult:
    """Check the ``candidate`` runtime mapping against the ``.env.example`` text.

    A documented variable is required unless its example value is empty
    (``KEY=``), which marks it optional.  Missing required keys raise ``missing_required``; keys in ``candidate`` that are not
    documented raise ``extra_key``; values that do not match their annotation
    raise ``type_mismatch``.  Sensitive values are masked in every issue.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str):
            raise TypeError(f"candidate keys must be strings, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate value of {key} must be a string, got {type(value).__name__}")
    entries = parse_env_example(env_example_text)
    documented = {entry.name: entry for entry in entries}
    issues: list[ContractIssue] = []
    for entry in entries:
        if entry.name not in candidate:
            # An empty example value marks the variable as optional.
            if entry.value == "":
                continue
            issues.append(
                ContractIssue(
                    MISSING_REQUIRED,
                    entry.name,
                    f"{entry.name} is required by .env.example but missing from the environment",
                )
            )
            continue
        raw = candidate[entry.name]
        shown = mask_value(entry.name, raw, entry.annotation)
        if entry.annotation is not None and not _matches(raw, entry.annotation):
            issues.append(
                ContractIssue(
                    TYPE_MISMATCH,
                    entry.name,
                    f"{entry.name} must be a valid {_type_label(entry.annotation)}",
                    shown,
                )
            )
    for name in sorted(candidate):
        if name not in documented:
            issues.append(
                ContractIssue(
                    EXTRA_KEY,
                    name,
                    f"{name} is set in the environment but not documented in .env.example",
                    mask_value(name, candidate[name]),
                )
            )
    issues.sort(key=lambda issue: (ISSUE_KINDS.index(issue.kind), issue.variable))
    return ContractCheckResult(tuple(issues), checked=len(candidate), documented=len(entries))
