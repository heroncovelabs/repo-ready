"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library.  :func:`parse_env_example` reads the template text into
:class:`EnvExampleEntry` records; :func:`check_env_contract` compares a
candidate mapping (for example ``os.environ``) with those records and returns a
:class:`ContractReport`.

The template
------------
Blank lines and ``#`` comments are skipped.  Every other line must read
``KEY=VALUE`` (optionally prefixed with ``export``); anything else raises
:class:`ValueError` naming the line number.  Values may be single or double
quoted (quotes are removed; ``#`` inside quotes is kept).  An unquoted value
ends at a ``#`` that starts the text or follows whitespace.  A duplicate key
raises :class:`ValueError`.

Inline annotations are read from the comment that follows the value:

- ``# type: int|bool|url|secret`` sets the declared type.  Without an
  annotation the type is ``str`` and nothing is type-checked.
- ``# optional`` (any comment containing the word ``optional``) marks the key
  as not required.  Every other documented key is required.

A key is ``secret`` when it is annotated ``secret`` or its name contains one of
the words in :data:`SENSITIVE_WORDS`.  Values of secret keys are never shown in
diagnostics: :func:`mask_value` returns :data:`MASK` instead.

Checking
--------
:func:`check_env_contract` reports, sorted by kind in :data:`KINDS` order and
then by variable name:

- ``missing_required``: a required documented key is absent from the candidate
  or has an empty value (error);
- ``type_mismatch``: a non-empty value does not fit its declared type (error);
- ``extra_undocumented``: a candidate key is not documented in the template
  (warning).

Diagnostic messages use :func:`mask_value`, so raw values of secret keys never
appear in any finding.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "ContractFinding",
    "ContractReport",
    "EnvExampleEntry",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
]

#: Declared types accepted in ``# type:`` annotations (``str`` is the default).
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

MISSING_REQUIRED = "missing_required"
TYPE_MISMATCH = "type_mismatch"
EXTRA_UNDOCUMENTED = "extra_undocumented"
KINDS: tuple[str, ...] = (MISSING_REQUIRED, TYPE_MISMATCH, EXTRA_UNDOCUMENTED)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

ERROR = "error"
WARNING = "warning"

#: Replacement shown in place of any secret value.
MASK = "***"

#: Words that make a variable name sensitive (matched as name segments).
SENSITIVE_WORDS: tuple[str, ...] = ("SECRET", "PASSWORD", "PASSWD", "TOKEN", "API_KEY", "PRIVATE_KEY", "CREDENTIAL")

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_ASSIGN_RE = re.compile(rf"(?:export\s+)?({_NAME})\s*=(.*)")
_ANNOTATION_RE = re.compile(r"type:\s*(\S+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INTEGER_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"(?:^|_)(?:" + "|".join(re.escape(word) for word in SENSITIVE_WORDS) + r")(?:_|$)",
)


@dataclass(frozen=True)
class EnvExampleEntry:
    """One documented key of a ``.env.example`` template."""

    name: str
    value: str
    type: str
    required: bool
    secret: bool
    line: int


@dataclass(frozen=True)
class ContractFinding:
    """One contract violation; ``message`` never contains a secret value."""

    kind: str
    severity: str
    variable: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`."""

    findings: tuple[ContractFinding, ...]
    documented: int
    checked: int

    @property
    def errors(self) -> int:
        """Number of error-severity findings."""
        return sum(1 for finding in self.findings if finding.severity == ERROR)

    @property
    def warnings(self) -> int:
        """Number of warning-severity findings."""
        return len(self.findings) - self.errors

    @property
    def ok(self) -> bool:
        """``True`` when there are no error-severity findings."""
        return self.errors == 0


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` has a sensitive word as a whole segment."""
    if not isinstance(name, str):
        raise TypeError(f"name must be a string, got {type(name).__name__}")
    return bool(_SENSITIVE_RE.search(name.upper()))


def mask_value(name: str, value: str, secret: bool | None = None) -> str:
    """Return ``value`` unless the key is secret, in which case :data:`MASK`.

    ``secret`` overrides the name-based decision when given.
    """
    if not isinstance(value, str):
        raise TypeError(f"value must be a string, got {type(value).__name__}")
    is_secret = is_sensitive_name(name) if secret is None else secret
    return MASK if is_secret else value


def _split_value(raw: str) -> tuple[str, str] | None:
    """Return ``(value, comment)`` for the text after ``=``; ``None`` if malformed."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        return raw[1:end], rest[1:] if rest else ""
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> tuple[EnvExampleEntry, ...]:
    """Parse ``.env.example`` text into entries, in template order.

    Raises :class:`TypeError` for non-text input and :class:`ValueError` for a
    malformed line, a duplicate key or an unknown ``# type:`` annotation.
    """
    if not isinstance(text, str):
        raise TypeError(f"template must be a string, got {type(text).__name__}")
    entries: list[EnvExampleEntry] = []
    seen: dict[str, int] = {}
    for number, line in enumerate(text.removeprefix("\ufeff").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGN_RE.fullmatch(stripped)
        split = _split_value(match.group(2)) if match else None
        if match is None or split is None:
            raise ValueError(f"line {number} is not a KEY=VALUE assignment")
        name = match.group(1)
        if name in seen:
            raise ValueError(f"{name} is defined on line {seen[name]} and again on line {number}")
        seen[name] = number
        value, comment = split
        annotation = _ANNOTATION_RE.search(comment)
        var_type = annotation.group(1) if annotation else "str"
        if var_type not in TYPES:
            raise ValueError(f"unknown type on line {number}: {var_type!r}")
        required = _OPTIONAL_RE.search(comment) is None
        secret = var_type == "secret" or is_sensitive_name(name)
        entries.append(EnvExampleEntry(name, value, var_type, required, secret, number))
    return tuple(entries)


def parse_env_example_file(path: str | os.PathLike[str]) -> tuple[EnvExampleEntry, ...]:
    """Read the ``.env.example`` file at ``path`` (UTF-8) and parse it.

    Raises :class:`TypeError` for a path that is not a string or path-like,
    :class:`OSError` when the file cannot be read and :class:`ValueError` for
    malformed content, as :func:`parse_env_example` does.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a string or path-like, got {type(path).__name__}")
    with open(path, encoding="utf-8") as handle:
        return parse_env_example(handle.read())


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INTEGER_RE.fullmatch(value))
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare ``candidate`` with the contract documented in ``example_text``.

    Raises :class:`TypeError` when ``candidate`` is not a mapping or holds
    non-string keys or values.  Parsing errors from :func:`parse_env_example`
    propagate as :class:`ValueError`.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    entries = parse_env_example(example_text)
    documented = {entry.name for entry in entries}
    findings: list[ContractFinding] = []
    for entry in entries:
        value = candidate.get(entry.name, "")
        if entry.required and value == "":
            findings.append(
                ContractFinding(
                    MISSING_REQUIRED,
                    ERROR,
                    entry.name,
                    f"{entry.name} is required but missing or empty",
                )
            )
        elif value != "" and not _matches_type(value, entry.type):
            shown = mask_value(entry.name, value, entry.secret)
            findings.append(
                ContractFinding(
                    TYPE_MISMATCH,
                    ERROR,
                    entry.name,
                    f"{entry.name}={shown} is not a valid {entry.type}",
                )
            )
    for name in candidate:
        if name not in documented:
            findings.append(
                ContractFinding(
                    EXTRA_UNDOCUMENTED,
                    WARNING,
                    name,
                    f"{name} is set but not documented in .env.example",
                )
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.variable))
    return ContractReport(tuple(findings), documented=len(entries), checked=len(candidate))
