"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always give the same
:class:`ContractResult`.

The template
------------
:func:`parse_env_example` reads ``.env.example`` text.  Blank lines and ``#``
comments are skipped.  Other lines read ``KEY=VALUE`` (an ``export`` prefix is
allowed).  Values may be single or double quoted; an unquoted value ends at a
`` #`` inline comment.  A key defined twice is an error.

Each inline comment may carry:

- ``# type: int|bool|url|secret`` to type the variable.  ``int`` takes an
  optionally signed integer, ``bool`` takes true/false, 1/0, yes/no or on/off
  (any case), ``url`` takes a value with a scheme and a host, and ``secret``
  takes any non-empty value.  Without an annotation no type is checked;
- ``optional`` to mark the key as not required.  Every other key is required.

A variable is *secret* when it is annotated ``type: secret`` or its name
contains PASSWORD, PASSWD, SECRET, TOKEN, APIKEY, API_KEY, PRIVATE_KEY or
CREDENTIAL.  Secret values never appear in diagnostics; they are replaced by
:data:`MASK`.

The check
---------
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with the template.  It reports required keys that are missing,
keys that the template does not document, and values that fail their type.
Diagnostics name variables and types but never print a secret value.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "ContractResult",
    "EnvExampleEntry",
    "TypeIssue",
    "check_env_contract",
    "is_sensitive_name",
    "load_env_example",
    "mask_value",
    "parse_env_example",
]

#: Accepted ``# type:`` annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement text for every secret value shown in a diagnostic.
MASK = "********"

_ASSIGN_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_TYPE_RE = re.compile(r"\btype:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(r"PASSWORD|PASSWD|SECRET|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvExampleEntry:
    """One ``KEY=VALUE`` line of a ``.env.example`` template.

    ``type`` is one of :data:`TYPES` or ``None`` when unannotated.
    """

    name: str
    value: str
    line: int
    type: str | None
    required: bool
    secret: bool


@dataclass(frozen=True)
class TypeIssue:
    """A candidate value that fails the type its template entry declares."""

    name: str
    expected: str
    display: str


@dataclass(frozen=True)
class ContractResult:
    """Outcome of :func:`check_env_contract`.

    ``missing`` lists required keys absent from the candidate, ``extra`` lists
    candidate keys the template does not document and ``type_errors`` lists
    values of the wrong type.  ``diagnostics`` holds one masked message per
    problem.
    """

    missing: tuple[str, ...]
    extra: tuple[str, ...]
    type_errors: tuple[TypeIssue, ...]
    diagnostics: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there is no missing, extra or mistyped key."""
        return not (self.missing or self.extra or self.type_errors)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when a variable name looks like it holds a secret."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(name: str, value: str) -> str:
    """Return ``value`` unchanged, or :data:`MASK` when ``name`` is sensitive."""
    return MASK if is_sensitive_name(name) else value


def _split_value(rest: str, number: int) -> tuple[str, str | None]:
    """Split the text after ``=`` into ``(value, comment)``; comment may be ``None``."""
    if rest[:1] in ("'", '"'):
        end = rest.find(rest[0], 1)
        if end == -1:
            raise ValueError(f"line {number}: unterminated quoted value")
        tail = rest[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return rest[1:end], (tail[1:] if tail else None)
    parts = re.split(r"\s#", rest, maxsplit=1)
    value = parts[0].strip()
    return value, (parts[1] if len(parts) == 2 else None)


def parse_env_example(text: str) -> tuple[EnvExampleEntry, ...]:
    """Parse ``.env.example`` text into entries in file order.

    Raises :class:`TypeError` for non-text input and :class:`ValueError` for a
    malformed line, an unterminated quote, an unknown ``type:`` annotation or a
    key defined twice.
    """
    if not isinstance(text, str):
        raise TypeError(f"envExampleText must be a string, got {type(text).__name__}")
    entries: list[EnvExampleEntry] = []
    defined: dict[str, int] = {}
    for number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGN_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {number}: not a KEY=VALUE assignment")
        name = match.group(1)
        value, comment = _split_value(match.group(2), number)
        if name in defined:
            raise ValueError(f"line {number}: {name} is already defined on line {defined[name]}")
        defined[name] = number
        var_type: str | None = None
        if comment is not None:
            type_match = _TYPE_RE.search(comment)
            if type_match is not None:
                var_type = type_match.group(1).lower()
                if var_type not in TYPES:
                    raise ValueError(f"line {number}: unknown type annotation {type_match.group(1)!r}")
        optional = comment is not None and _OPTIONAL_RE.search(comment) is not None
        secret = var_type == "secret" or is_sensitive_name(name)
        entries.append(EnvExampleEntry(name, value, number, var_type, not optional, secret))
    return tuple(entries)


def load_env_example(path: str | os.PathLike[str]) -> tuple[EnvExampleEntry, ...]:
    """Read the ``.env.example`` file at ``path`` and parse it as :func:`parse_env_example` does.

    Raises :class:`TypeError` when ``path`` is not a path-like object,
    :class:`FileNotFoundError` when the file does not exist and
    :class:`ValueError` for a malformed template.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a str or path-like object, got {type(path).__name__}")
    with open(path, encoding="utf-8-sig") as handle:
        return parse_env_example(handle.read())


def _value_matches(value: str, var_type: str | None) -> bool:
    if var_type is None:
        return True
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value))
    if var_type == "bool":
        return value.lower() in _BOOL_VALUES
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return bool(value)  # secret: any non-empty value


def check_env_contract(
    envExampleText: str,
    candidate: Mapping[str, str],
) -> ContractResult:
    """Compare ``candidate`` with the ``.env.example`` text ``envExampleText``.

    Raises :class:`TypeError` when the template is not text or the candidate is
    not a mapping of strings to strings, and :class:`ValueError` for a malformed
    template (see :func:`parse_env_example`).
    """
    entries = parse_env_example(envExampleText)
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    documented = {entry.name for entry in entries}
    missing = tuple(entry.name for entry in entries if entry.required and entry.name not in candidate)
    extra = tuple(sorted(name for name in candidate if name not in documented))
    type_errors: list[TypeIssue] = []
    diagnostics: list[str] = []
    for name in missing:
        diagnostics.append(f"missing required variable {name}")
    for name in extra:
        diagnostics.append(f"undocumented variable {name} is not in .env.example")
    for entry in entries:
        if entry.name not in candidate:
            continue
        value = candidate[entry.name]
        if _value_matches(value, entry.type):
            continue
        expected = entry.type or "string"
        display = MASK if entry.secret else value
        type_errors.append(TypeIssue(entry.name, expected, display))
        diagnostics.append(f"{entry.name} is not a valid {expected} (value {display})")
    return ContractResult(missing, extra, tuple(type_errors), tuple(diagnostics))
