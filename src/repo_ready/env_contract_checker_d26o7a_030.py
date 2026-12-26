"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
template text into :class:`ExampleEntry` records; :func:`check_env_contract`
compares a candidate ``mapping`` of runtime values with those records and
returns a :class:`ContractReport`.

Template syntax
---------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted
(a ``#`` inside quotes is kept); an unquoted value ends at a `` #`` comment.
An inline annotation ``# type: int|bool|url|secret`` on the assignment line
declares the expected type.  Without an annotation the type is ``string``
(no check).  Every documented key is required.

Secrets
-------
A key is secret when it is annotated ``# type: secret`` or its name is
sensitive (contains ``PASSWORD``, ``PASSWD``, ``SECRET``, ``TOKEN``,
``CREDENTIAL``, ``PRIVATE`` or ends with ``KEY``).  Secret values are never
shown: every diagnostic and every ``shown`` field holds :data:`MASK` instead.
Malformed-line errors report line numbers only, never line contents.

Malformed templates raise :class:`EnvExampleError` (a :class:`ValueError`).
Wrong argument types raise :class:`TypeError`.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPE_NAMES",
    "ContractReport",
    "EnvExampleError",
    "ExampleEntry",
    "TypeMismatch",
    "check_env_contract",
    "parse_env_example",
    "parse_env_example_file",
    "render_diagnostics",
]

#: Annotation names accepted in ``# type: ...`` comments.
TYPE_NAMES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement shown in place of any secret value.
MASK = "********"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_ASSIGN_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*(\S+)\s*")
_COMMENT_START_RE = re.compile(r"(?:^|\s)#")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(r"PASSWORD|PASSWD|SECRET|TOKEN|CREDENTIAL|PRIVATE|(?:^|_)KEY$")


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example``; messages carry line numbers only."""


@dataclass(frozen=True)
class ExampleEntry:
    """One documented variable: its name, declared type, secret flag and 1-based line."""

    name: str
    type: str
    secret: bool
    line: int


@dataclass(frozen=True)
class TypeMismatch:
    """A candidate value that does not match its declared type.

    ``shown`` is the masked value for secrets, otherwise the value's ``repr``.
    """

    name: str
    expected: str
    shown: str


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`; all tuples are sorted."""

    missing: tuple[str, ...]
    extra: tuple[str, ...]
    mismatches: tuple[TypeMismatch, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when nothing is missing, extra or mistyped."""
        return not (self.missing or self.extra or self.mismatches)


def _is_sensitive(name: str) -> bool:
    return _SENSITIVE_RE.search(name.upper()) is not None


def _split_value(raw: str) -> tuple[str, str] | None:
    """Split the text after ``=`` into ``(value, trailing_comment)``.

    Returns ``None`` for an unterminated quote or junk after a closing quote.
    """
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        return raw[1:end], rest
    match = _COMMENT_START_RE.search(raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.start() :].strip()


def _annotation(comment: str, line: int) -> str | None:
    """Return the declared type from a trailing comment, or ``None``."""
    match = _ANNOTATION_RE.fullmatch(comment)
    if match is None:
        return None
    declared = match.group(1)
    if declared not in TYPE_NAMES:
        raise EnvExampleError(f"line {line}: unknown type annotation {declared!r}")
    return declared


def parse_env_example(text: str) -> tuple[ExampleEntry, ...]:
    """Parse ``.env.example`` text into entries in file order.

    Raises :class:`EnvExampleError` for a malformed line, an unknown type
    annotation or a key defined twice, and :class:`TypeError` for non-text.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example must be a string, got {type(text).__name__}")
    entries: dict[str, ExampleEntry] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGN_RE.fullmatch(stripped)
        parts = _split_value(match.group(2)) if match else None
        if match is None or parts is None:
            raise EnvExampleError(f"line {number}: not a KEY=VALUE assignment")
        name = match.group(1)
        if name in entries:
            raise EnvExampleError(
                f"line {number}: {name} is already defined on line {entries[name].line}"
            )
        declared = _annotation(parts[1], number) or "string"
        secret = declared == "secret" or _is_sensitive(name)
        entries[name] = ExampleEntry(name, declared, secret, number)
    return tuple(entries.values())


def parse_env_example_file(path: str | os.PathLike[str]) -> tuple[ExampleEntry, ...]:
    """Read the UTF-8 ``.env.example`` file at ``path`` and parse it.

    Raises :class:`TypeError` when ``path`` is not a string or path-like,
    :class:`OSError` when the file cannot be read and :class:`EnvExampleError`
    for a malformed template.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like, got {type(path).__name__}")
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def _type_ok(value: str, declared: str) -> bool:
    if declared == "int":
        return _INT_RE.fullmatch(value) is not None
    if declared == "bool":
        return value.lower() in _BOOLEANS
    if declared == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(example_text: str, mapping: Mapping[str, str]) -> ContractReport:
    """Compare the candidate ``mapping`` with the contract in ``example_text``.

    Every documented key is required.  A key present in ``mapping`` whose
    value fails its declared type (``int``, ``bool``, ``url``) is a mismatch;
    ``string`` and ``secret`` values are never type-checked.  Keys in
    ``mapping`` that the template does not document are extra.  Secret values
    are replaced by :data:`MASK` in every mismatch.

    Raises :class:`TypeError` for non-string names or values and
    :class:`EnvExampleError` for a malformed template.
    """
    if not isinstance(mapping, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(mapping).__name__}")
    for key, value in mapping.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    entries = parse_env_example(example_text)
    documented = {entry.name for entry in entries}
    missing = tuple(sorted(entry.name for entry in entries if entry.name not in mapping))
    extra = tuple(sorted(key for key in mapping if key not in documented))
    mismatches: list[TypeMismatch] = []
    for entry in sorted(entries, key=lambda item: item.name):
        if entry.name not in mapping or entry.type in ("string", "secret"):
            continue
        value = mapping[entry.name]
        if _type_ok(value, entry.type):
            continue
        shown = MASK if entry.secret else repr(value)
        mismatches.append(TypeMismatch(entry.name, entry.type, shown))
    return ContractReport(missing, extra, tuple(mismatches))


def render_diagnostics(report: ContractReport) -> list[str]:
    """Return human-readable diagnostic lines for ``report``; never raw secrets."""
    lines = [f"missing: {name}" for name in report.missing]
    lines.extend(f"extra: {name}" for name in report.extra)
    lines.extend(
        f"mismatch: {item.name} expected {item.expected}, got {item.shown}" for item in report.mismatches
    )
    return lines
