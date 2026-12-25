"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library.  :func:`parse_env_example` reads the template text into
:class:`ExampleEntry` records.  :func:`check_env_contract` compares a candidate
mapping (for example ``os.environ``) with those entries and returns an
:class:`EnvCheckReport`.

Template syntax
---------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted; an
unquoted value ends at a `` #`` inline comment.  An inline comment may carry a
type annotation ``# type: int|bool|url|secret``.  A key without an annotation
accepts any text.  The first definition of a key wins only when it is not a
duplicate: a repeated key is an error.

Contract rules
--------------
- Every documented key is required: a key missing from the candidate is a
  missing-required finding.
- Candidate keys absent from the template are extra, undocumented findings.
- ``int`` values must be an optionally signed decimal integer; ``bool`` values
  must be one of ``true/false/1/0/yes/no/on/off`` (case-insensitive); ``url``
  values need a scheme and a network location.  An empty value fails these
  checks.  ``secret`` and unannotated keys are not type checked.
- A key is *secret* when it is annotated ``secret`` or its name contains a
  sensitive marker (for example ``PASSWORD`` or ``TOKEN``).  The value of a
  secret key is never shown in diagnostics; it is replaced by :data:`MASK`.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPE_ANNOTATIONS",
    "EnvCheckReport",
    "EnvContractError",
    "ExampleEntry",
    "TypeMismatch",
    "check_env_contract",
    "is_secret",
    "is_sensitive_name",
    "parse_env_example",
    "parse_env_example_file",
]

#: Accepted values of the ``# type:`` annotation.
TYPE_ANNOTATIONS: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement shown in place of any secret value.
MASK = "***"

SENSITIVE_MARKERS: tuple[str, ...] = (
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "PRIVATE_KEY",
    "API_KEY",
    "CREDENTIAL",
)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_KEY_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_INLINE_COMMENT_RE = re.compile(r"(?:^|\s)#")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*([A-Za-z]+)", re.IGNORECASE)
_INTEGER_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvContractError(ValueError):
    """Raised when a ``.env.example`` template is malformed."""


@dataclass(frozen=True)
class ExampleEntry:
    """One documented variable from a ``.env.example`` template."""

    name: str
    value: str
    annotation: str | None
    line: int

    @property
    def secret(self) -> bool:
        """Return ``True`` when the value must be masked in diagnostics."""
        return is_secret(self.name, self.annotation)


@dataclass(frozen=True)
class TypeMismatch:
    """A candidate value that does not satisfy its annotated type.

    ``shown`` is the value as it may appear in diagnostics: :data:`MASK` for
    secret keys, the raw value otherwise.
    """

    key: str
    expected: str
    shown: str
    masked: bool

    @property
    def message(self) -> str:
        """Return a human readable description that never leaks a masked value."""
        return f"{self.key} expects {self.expected}, got {self.shown}"


@dataclass(frozen=True)
class EnvCheckReport:
    """Result of :func:`check_env_contract`; all tuples are sorted."""

    missing_required: tuple[str, ...]
    extra_undocumented: tuple[str, ...]
    type_errors: tuple[TypeMismatch, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings at all."""
        return not (self.missing_required or self.extra_undocumented or self.type_errors)

    def diagnostics(self) -> tuple[str, ...]:
        """Return one diagnostic line per finding, with secrets masked."""
        lines = [f"missing required variable: {key}" for key in self.missing_required]
        lines += [f"undocumented variable: {key}" for key in self.extra_undocumented]
        lines += [f"type error: {mismatch.message}" for mismatch in self.type_errors]
        return tuple(lines)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` contains a sensitive marker (case-insensitive)."""
    upper = name.upper()
    return any(marker in upper for marker in SENSITIVE_MARKERS)


def is_secret(name: str, annotation: str | None) -> bool:
    """Return ``True`` for ``secret``-annotated or sensitive-named keys."""
    return annotation == "secret" or is_sensitive_name(name)


def _split_value(rest: str, line: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    if rest[:1] in ("'", '"'):
        end = rest.find(rest[0], 1)
        if end == -1:
            raise EnvContractError(f"line {line} has an unterminated quoted value")
        after = rest[end + 1 :].strip()
        if after and not after.startswith("#"):
            raise EnvContractError(f"line {line} has text after a quoted value")
        return rest[1:end], after
    match = _INLINE_COMMENT_RE.search(rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.start() :]


def _annotation_of(comment: str, line: int) -> str | None:
    match = _ANNOTATION_RE.search(comment)
    if match is None:
        return None
    annotation = match.group(1).lower()
    if annotation not in TYPE_ANNOTATIONS:
        raise EnvContractError(f"line {line} has an unknown type annotation")
    return annotation


def parse_env_example(text: str) -> dict[str, ExampleEntry]:
    """Parse ``.env.example`` text into entries keyed by variable name.

    Raises :class:`TypeError` for non-text input and :class:`EnvContractError`
    for a malformed line, an unknown type annotation or a duplicate key.  Error
    messages name the line number but never echo a value.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example must be a string, got {type(text).__name__}")
    entries: dict[str, ExampleEntry] = {}
    for number, raw_line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _KEY_RE.fullmatch(stripped)
        if match is None:
            raise EnvContractError(f"line {number} is not a KEY=VALUE assignment")
        name, rest = match.group(1), match.group(2)
        value, comment = _split_value(rest, number)
        annotation = _annotation_of(comment, number)
        if name in entries:
            raise EnvContractError(f"line {number} repeats {name}, which is already defined")
        entries[name] = ExampleEntry(name, value, annotation, number)
    return entries


def parse_env_example_file(path: str | os.PathLike[str]) -> dict[str, ExampleEntry]:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it.

    Raises :class:`TypeError` for a path of the wrong type, :class:`OSError`
    when the file cannot be read and :class:`EnvContractError` for a malformed
    template.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like, got {type(path).__name__}")
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def _matches(annotation: str | None, value: str) -> bool:
    if annotation == "int":
        return bool(_INTEGER_RE.fullmatch(value))
    if annotation == "bool":
        return value.lower() in _BOOLEANS
    if annotation == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def _validate_candidate(candidate: object) -> Mapping[str, str]:
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    return candidate


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvCheckReport:
    """Compare ``candidate`` with the contract documented in ``example_text``.

    Raises :class:`TypeError` for a non-mapping candidate or non-string keys or
    values, and :class:`EnvContractError` for a malformed template.
    """
    entries = parse_env_example(example_text)
    values = _validate_candidate(candidate)
    missing = tuple(sorted(name for name in entries if name not in values))
    extra = tuple(sorted(name for name in values if name not in entries))
    mismatches: list[TypeMismatch] = []
    for name in sorted(entries):
        entry = entries[name]
        if name not in values or entry.annotation in (None, "secret"):
            continue
        value = values[name]
        if _matches(entry.annotation, value):
            continue
        masked = is_secret(name, entry.annotation)
        mismatches.append(
            TypeMismatch(
                key=name,
                expected=entry.annotation,
                shown=MASK if masked else repr(value),
                masked=masked,
            )
        )
    return EnvCheckReport(missing, extra, tuple(mismatches))
