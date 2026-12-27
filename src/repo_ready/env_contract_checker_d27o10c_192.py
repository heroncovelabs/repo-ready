"""Deterministic contract checker between a ``.env.example`` and runtime env.

``parse_env_example`` reads a ``.env.example`` text and returns one
``EnvSpec`` per documented key. Supported syntax:

- blank lines and full-line ``#`` comments are ignored;
- ``KEY=value`` with an optional ``export`` prefix;
- values in single or double quotes (double quotes honour ``\\"`` and ``\\\\``),
  unquoted values drop a trailing `` # comment``;
- inline type annotations written as a trailing comment:
  ``# type: int``, ``# type: bool``, ``# type: url`` or ``# type: secret``.

A documented key with an empty value is *required*; a key with a value is
optional and that value is its default. A key is *secret* when it is annotated
``type: secret`` or when one of its ``_``-separated name parts is a sensitive
word (``TOKEN``, ``PASSWORD``, ...).

``validate_env`` compares a candidate mapping (for example the runtime
environment) with the spec and reports missing required keys, extra
undocumented keys and type mismatches. Every diagnostic produced by
``ContractReport.lines`` masks the values of secret keys; raw secret values
never appear in any output.

Only the Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SENSITIVE_NAME_PARTS",
    "VALID_TYPES",
    "ContractError",
    "ContractReport",
    "EnvSpec",
    "TypeIssue",
    "is_sensitive_name",
    "load_env_example",
    "mask_value",
    "parse_env_example",
    "validate_env",
]

MASK = "***MASKED***"

VALID_TYPES: frozenset[str] = frozenset({"int", "bool", "url", "secret"})

# A key name is sensitive when one of its ``_``-separated parts is in this set.
SENSITIVE_NAME_PARTS: frozenset[str] = frozenset(
    {"APIKEY", "CREDENTIAL", "CREDENTIALS", "KEY", "PASSWD", "PASSWORD", "PRIVATE", "PWD", "SECRET", "TOKEN"}
)

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_INLINE_COMMENT = re.compile(r"\s+#(.*)$")
_TYPE_ANNOTATION = re.compile(r"^type:\s*(\S*)\s*$", re.IGNORECASE)
_INT = re.compile(r"^[+-]?\d+$")
_BOOL_WORDS: frozenset[str] = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class ContractError(ValueError):
    """Raised when a ``.env.example`` cannot be parsed. Messages never echo values."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    default: str
    type_hint: str | None
    required: bool
    secret: bool


@dataclass(frozen=True)
class TypeIssue:
    """A candidate value that does not match its documented type."""

    name: str
    expected: str
    value: str
    secret: bool

    def describe(self) -> str:
        shown = MASK if self.secret else repr(self.value)
        return f"type error: {self.name} expected {self.expected}, got {shown}"


@dataclass(frozen=True)
class ContractReport:
    """Result of comparing a candidate environment with a spec."""

    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    type_errors: tuple[TypeIssue, ...] = ()

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.type_errors)

    def lines(self) -> list[str]:
        """Deterministic, masked diagnostic lines (empty when ``ok``)."""
        out = [f"missing required: {name}" for name in self.missing]
        out.extend(f"extra undocumented: {name}" for name in self.extra)
        out.extend(issue.describe() for issue in self.type_errors)
        return out


def is_sensitive_name(name: str) -> bool:
    """True when the key name contains a sensitive ``_``-separated part."""
    return any(part.upper() in SENSITIVE_NAME_PARTS for part in name.split("_"))


def mask_value(name: str, value: str, *, secret: bool | None = None) -> str:
    """Return ``value`` unless the key is secret/sensitive, then ``MASK``."""
    is_secret = is_sensitive_name(name) if secret is None else secret
    return MASK if is_secret else value


def _parse_value(raw: str, lineno: int) -> tuple[str, str | None]:
    """Split the right-hand side into (value, comment-or-None)."""
    lead_space = raw[:1].isspace()
    raw = raw.lstrip()
    if lead_space and raw.startswith("#"):  # ``KEY=  # type: int``: empty value plus comment
        return "", raw[1:]
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        i = 1
        while i < len(raw):
            ch = raw[i]
            if quote == '"' and ch == "\\" and i + 1 < len(raw) and raw[i + 1] in ('"', "\\"):
                chars.append(raw[i + 1])
                i += 2
                continue
            if ch == quote:
                break
            chars.append(ch)
            i += 1
        else:
            raise ContractError(f"line {lineno}: unterminated quoted value")
        rest = raw[i + 1 :].strip()
        if not rest:
            return "".join(chars), None
        if rest.startswith("#"):
            return "".join(chars), rest[1:]
        raise ContractError(f"line {lineno}: unexpected text after quoted value")
    raw = raw.strip()
    match = _INLINE_COMMENT.search(raw)
    if match:
        return raw[: match.start()].strip(), match.group(1)
    return raw.strip(), None


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into ``{name: EnvSpec}`` (sorted by name)."""
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT.match(stripped)
        if not match:
            raise ContractError(f"line {lineno}: not a KEY=value assignment")
        name, raw = match.group(1), match.group(2)
        value, comment = _parse_value(raw, lineno)
        type_hint: str | None = None
        if comment is not None:
            annotation = _TYPE_ANNOTATION.match(comment.strip())
            if annotation:
                word = annotation.group(1).lower()
                if word not in VALID_TYPES:
                    raise ContractError(f"line {lineno}: unknown type annotation {word!r}")
                type_hint = word
        if name in specs:
            raise ContractError(f"line {lineno}: duplicate key {name}")
        specs[name] = EnvSpec(
            name=name,
            default=value,
            type_hint=type_hint,
            required=value == "",
            secret=type_hint == "secret" or is_sensitive_name(name),
        )
    return {name: specs[name] for name in sorted(specs)}


def load_env_example(path: str | Path) -> dict[str, EnvSpec]:
    """Read and parse a ``.env.example`` file (UTF-8)."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _type_ok(type_hint: str, value: str) -> bool:
    if type_hint == "int":
        return _INT.match(value) is not None
    if type_hint == "bool":
        return value.lower() in _BOOL_WORDS
    if type_hint == "url":
        parts = urlsplit(value)
        return bool(parts.scheme) and parts.scheme.isalnum() and bool(parts.netloc)
    return True  # "secret" accepts any non-empty value


def validate_env(spec: Mapping[str, EnvSpec], candidate: Mapping[str, str]) -> ContractReport:
    """Compare a candidate mapping with the spec.

    - missing: required spec keys that are absent or empty in ``candidate``;
    - extra: candidate keys with no spec entry;
    - type_errors: non-empty candidate values failing their ``type`` annotation.
    Empty optional values are treated as unset and are not type-checked.
    """
    missing: list[str] = []
    type_errors: list[TypeIssue] = []
    for name in sorted(spec):
        entry = spec[name]
        value = candidate.get(name)
        if value is None or value == "":
            if entry.required:
                missing.append(name)
            continue
        if entry.type_hint and entry.type_hint != "secret" and not _type_ok(entry.type_hint, value):
            type_errors.append(TypeIssue(name, entry.type_hint, value, entry.secret))
    extra = sorted(name for name in candidate if name not in spec)
    return ContractReport(missing=tuple(missing), extra=tuple(extra), type_errors=tuple(type_errors))
