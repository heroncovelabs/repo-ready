"""Deterministic ``.env.example`` versus runtime environment contract checker.

:func:`parse_env_example` turns ``.env.example`` text into a contract and
:func:`check_env_contract` compares a candidate mapping (for example a copy of
``os.environ``) with it.  Nothing is read from disk or from the process
environment: both inputs are supplied by the caller.

Template syntax
---------------
- blank lines and lines starting with ``#`` are ignored;
- ``KEY=value`` lines, optionally prefixed with ``export``, declare a required key;
- values may be unquoted, single-quoted (literal) or double-quoted (with
  ``\\n``, ``\\r``, ``\\t``, ``\\"`` and ``\\\\`` escapes); ``#`` inside quotes is
  part of the value, and an unquoted ``#`` starts a comment only at the start of
  the value or after whitespace;
- an inline comment ``# type: int|bool|url|secret`` sets the type of a key;
  keys without one are plain strings.
- a repeated key takes its last declaration, but stays secret if any
  declaration marked it so.

Type rules
----------
``int`` is an optionally signed run of ASCII digits; ``bool`` is one of
:data:`BOOL_VALUES` (any case); ``url`` has a scheme and a host and no
whitespace; ``secret`` and plain strings accept any value.

Masking
-------
Diagnostics never contain the value of a secret-annotated or sensitive-named
key.  A value of another key is also replaced by :data:`MASK` when it contains a
sensitive value or looks like it carries credentials (``@``, ``?`` or ``=``).
Error messages report line numbers and key names, never values.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "BOOL_VALUES",
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractReport",
    "EnvDiagnostic",
    "EnvExampleError",
    "EnvSpecEntry",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Fixed replacement for hidden values; it does not reveal their length.
MASK = "********"
#: Accepted type annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")
#: Accepted ``bool`` spellings, compared case-insensitively.
BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

#: Diagnostic kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)

_STRING = "str"
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_ASSIGNMENT_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z0-9_]*)")
_COMMENT_RE = re.compile(r"(?:^|\s)#")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}
_SENSITIVE_PARTS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PASSPHRASE",
    "PWD",
    "TOKEN",
    "CREDENTIAL",
    "PRIVATE",
    "APIKEY",
)
_SENSITIVE_WORDS = frozenset({"KEY", "KEYS", "PASS", "AUTH", "DSN", "SALT", "COOKIE"})


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example``; the message never holds values."""


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when the variable name suggests it holds a secret."""
    upper = name.upper()
    if any(part in upper for part in _SENSITIVE_PARTS):
        return True
    return not _SENSITIVE_WORDS.isdisjoint(re.split(r"[^A-Z0-9]+", upper))


def _looks_credentialed(value: str) -> bool:
    return any(char in value for char in "@?=")


@dataclass(frozen=True, repr=False)
class EnvSpecEntry:
    """One key declared by ``.env.example``.

    ``type`` is one of :data:`TYPES` or ``"str"``; ``default`` is the parsed
    template value and ``line`` its 1-based line.  ``repr`` masks the value of a
    sensitive entry.
    """

    key: str
    type: str
    default: str
    line: int

    @property
    def sensitive(self) -> bool:
        """Whether the value must be hidden."""
        return self.type == "secret" or is_sensitive_name(self.key)

    def __repr__(self) -> str:
        hidden = self.sensitive or _looks_credentialed(self.default)
        default = MASK if hidden else self.default
        return (
            f"EnvSpecEntry(key={self.key!r}, type={self.type!r}, "
            f"default={default!r}, line={self.line})"
        )


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Diagnostics sorted by kind (:data:`KINDS` order), then key."""

    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not self.diagnostics

    def _keys(self, kind: str) -> tuple[str, ...]:
        return tuple(item.key for item in self.diagnostics if item.kind == kind)

    @property
    def missing(self) -> tuple[str, ...]:
        """Documented keys absent from the candidate."""
        return self._keys(MISSING_KEY)

    @property
    def extra(self) -> tuple[str, ...]:
        """Candidate keys the template does not document."""
        return self._keys(EXTRA_KEY)

    @property
    def mismatched(self) -> tuple[str, ...]:
        """Keys whose value does not match the annotated type."""
        return self._keys(TYPE_MISMATCH)

    def render(self) -> str:
        """Return one ``kind: message`` line per diagnostic, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.diagnostics)


def _parse_value(raw: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    text = raw.strip()
    if not text.startswith(("'", '"')):
        # Search ``raw`` so that whitespace before a leading ``#`` still counts.
        match = _COMMENT_RE.search(raw)
        if match is None:
            return text, ""
        return raw[: match.start()].strip(), raw[match.start() :].strip()

    quote = text[0]
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == quote:
            rest = text[index + 1 :].strip()
            if rest and not rest.startswith("#"):
                raise EnvExampleError(f"line {line}: unexpected text after closing quote")
            return "".join(chars), rest
        if quote == '"' and char == "\\" and text[index + 1 : index + 2] in _ESCAPES:
            chars.append(_ESCAPES[text[index + 1]])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise EnvExampleError(f"line {line}: unterminated quoted value")


def _parse_type(comment: str, line: int) -> str:
    found = [name.lower() for name in _ANNOTATION_RE.findall(comment)]
    if any(name not in TYPES for name in found):
        raise EnvExampleError(f"line {line}: unknown type annotation, expected one of {TYPES}")
    if "secret" in found:
        return "secret"
    return found[0] if found else _STRING


def parse_env_example(text: str) -> dict[str, EnvSpecEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in first-seen order.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: For a line that is not an assignment, a badly quoted
            value or an unknown type annotation.
    """
    if not isinstance(text, str):
        raise TypeError(f"template must be a string, got {type(text).__name__}")
    entries: dict[str, EnvSpecEntry] = {}
    for number, raw_line in enumerate(text.removeprefix(_BOM).split("\n"), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT_RE.fullmatch(line)
        if match is None:
            raise EnvExampleError(f"line {number}: expected KEY=value")
        key = match.group(1)
        value, comment = _parse_value(match.group(2), number)
        kind = _parse_type(comment, number)
        previous = entries.get(key)
        if previous is not None and previous.type == "secret":
            kind = "secret"
        entries[key] = EnvSpecEntry(key, kind, value, number)
    return entries


def _matches(kind: str, value: str) -> bool:
    if kind == "int":
        return _INT_RE.fullmatch(value) is not None
    if kind == "bool":
        return value.lower() in BOOL_VALUES
    if kind == "url":
        if any(char.isspace() for char in value):
            return False
        try:
            parts = urlsplit(value)
            parts.port  # Raises ValueError for a non-numeric or out-of-range port.
        except ValueError:
            return False
        return bool(parts.scheme and parts.hostname)
    return True


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvContractReport:
    """Validate ``candidate`` against the ``.env.example`` contract.

    Every documented key is required.  Neither input is modified.

    Raises:
        TypeError: When ``example_text`` is not a string, ``candidate`` is not a
            mapping, or one of its keys or values is not a string.
        EnvExampleError: When the template is malformed.
    """
    entries = parse_env_example(example_text)
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str):
            raise TypeError(f"candidate keys must be strings, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"value of {key!r} must be a string, got {type(value).__name__}")

    secrets = {entry.default for entry in entries.values() if entry.sensitive}
    secrets.update(
        value
        for key, value in candidate.items()
        if is_sensitive_name(key) or (key in entries and entries[key].sensitive)
    )
    secrets.discard("")

    found: list[EnvDiagnostic] = []
    for key in sorted(set(entries) - set(candidate)):
        found.append(EnvDiagnostic(MISSING_KEY, key, f"required key {key!r} is not set"))
    for key in sorted(set(candidate) - set(entries)):
        found.append(EnvDiagnostic(EXTRA_KEY, key, f"key {key!r} is not documented"))
    for key in sorted(set(entries) & set(candidate)):
        entry = entries[key]
        value = candidate[key]
        if _matches(entry.type, value):
            continue
        hidden = (
            entry.sensitive
            or _looks_credentialed(value)
            or any(secret in value for secret in secrets)
        )
        shown = MASK if hidden else value
        message = f"key {key!r} expects type {entry.type}, got {shown!r}"
        found.append(EnvDiagnostic(TYPE_MISMATCH, key, message))
    return EnvContractReport(tuple(found))
