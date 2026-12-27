"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file and returns an
``EnvContract``. Supported syntax:

- blank lines and full-line comments (``# ...``) are ignored;
- ``KEY=value``, with optional single or double quotes around the value;
- an inline trailing comment (``# ...``) after an unquoted or quoted value;
- an inline type annotation ``# type: int|bool|url|secret`` on the key's line.

A key is *required* when its documented value is empty. A key is *secret*
when it is annotated ``# type: secret`` or its name looks sensitive
(``PASSWORD``, ``TOKEN``, ``API_KEY``, ``PRIVATE_KEY``, ...).

``validate_env(contract, candidate)`` compares a runtime mapping against the
contract and reports missing required keys, extra undocumented keys and type
mismatches. Values of secret or sensitive keys are never placed in any
diagnostic: ``mask_value`` replaces them with a fixed mask, and type mismatch
messages name only the expected type.

Only the Python standard library is used; results are deterministic and
findings are sorted by key and kind.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "EnvContract",
    "EnvEntry",
    "EnvFinding",
    "ValidationReport",
    "mask_value",
    "masked_candidate",
    "parse_env_example",
    "validate_env",
]

MASK = "********"

TYPES = ("int", "bool", "url", "secret")

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_ANNOTATION_RE = re.compile(r"#\s*type:\s*([A-Za-z]+)\b")
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as sensitive.
_SENSITIVE_NAME_FRAGMENTS = ("accesskey", "apikey", "credential", "passwd", "password", "privatekey", "secret", "token")


@dataclass(frozen=True)
class EnvEntry:
    key: str
    default: str
    type: str | None
    required: bool
    secret: bool
    line: int


@dataclass(frozen=True)
class EnvContract:
    entries: Mapping[str, EnvEntry] = field(default_factory=dict)

    def keys(self) -> list[str]:
        return sorted(self.entries)


@dataclass(frozen=True)
class EnvFinding:
    kind: str  # "missing_required" | "extra_undocumented" | "type_mismatch"
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


@dataclass(frozen=True)
class ValidationReport:
    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def of_kind(self, kind: str) -> list[EnvFinding]:
        return [f for f in self.findings if f.kind == kind]

    def render(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(str(f) for f in self.findings)


def _is_sensitive_name(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SENSITIVE_NAME_FRAGMENTS)


def mask_value(key: str, value: object, *, secret: bool = False) -> str:
    """Return ``value`` unchanged unless the key is secret or sensitive-named, then ``MASK``.

    Pass ``secret=True`` for contract entries flagged secret by annotation.
    """
    if secret or _is_sensitive_name(key):
        return MASK
    return str(value)


def masked_candidate(contract: EnvContract, candidate: Mapping[str, object]) -> dict[str, str]:
    """Return the candidate mapping with secret or sensitive values replaced by ``MASK``."""
    result: dict[str, str] = {}
    for key in sorted(candidate):
        entry = contract.entries.get(key)
        result[key] = mask_value(key, candidate[key], secret=bool(entry and entry.secret))
    return result


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the raw text after ``=`` into (value, trailing comment or '')."""
    stripped = raw.strip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        end = stripped.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        value = stripped[1:end]
        rest = stripped[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, rest
    idx = stripped.find("#")
    if idx == -1:
        return stripped, ""
    # An inline comment needs whitespace before '#' (or the value is empty).
    if idx == 0 or stripped[idx - 1].isspace():
        return stripped[:idx].rstrip(), stripped[idx:]
    return stripped, ""


def parse_env_example(text: str) -> EnvContract:
    """Parse ``.env.example`` text into an ``EnvContract``.

    Raises ``ValueError`` on malformed lines, invalid key names, duplicate keys,
    unknown ``# type:`` annotations or unterminated quotes.
    """
    entries: dict[str, EnvEntry] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            raise ValueError(f"line {lineno}: expected KEY=value")
        key, _, raw = stripped.partition("=")
        key = key.strip()
        if not _KEY_RE.match(key):
            raise ValueError(f"line {lineno}: invalid key name {key!r}")
        if key in entries:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(raw, lineno)
        annotation = _TYPE_ANNOTATION_RE.search(comment)
        type_name: str | None = None
        if annotation:
            type_name = annotation.group(1).lower()
            if type_name not in TYPES:
                raise ValueError(f"line {lineno}: unknown type annotation {annotation.group(1)!r}")
        secret = type_name == "secret" or _is_sensitive_name(key)
        entries[key] = EnvEntry(
            key=key,
            default=value,
            type=type_name,
            required=value == "",
            secret=secret,
            line=lineno,
        )
    return EnvContract(entries=entries)


def _check_type(type_name: str, value: str) -> bool:
    if type_name == "int":
        return bool(_INT_RE.match(value))
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        parts = urlsplit(value)
        return parts.scheme.lower() in ("http", "https") and bool(parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def validate_env(contract: EnvContract, candidate: Mapping[str, object]) -> ValidationReport:
    """Compare a runtime mapping with ``contract``.

    Reports ``missing_required`` for required keys that are absent or empty,
    ``extra_undocumented`` for candidate keys not in the contract, and
    ``type_mismatch`` for typed keys whose non-empty value fails the check.
    Raw values of secret or sensitive keys never appear in the messages.
    """
    findings: list[EnvFinding] = []
    for key in sorted(contract.entries):
        entry = contract.entries[key]
        raw = candidate.get(key)
        value = "" if raw is None else str(raw)
        if value == "":
            if entry.required:
                findings.append(EnvFinding("missing_required", key, "required key is missing or empty"))
            continue
        if entry.type is not None and not _check_type(entry.type, value):
            findings.append(EnvFinding("type_mismatch", key, f"value does not match expected type {entry.type}"))
    for key in sorted(candidate):
        if key not in contract.entries:
            findings.append(EnvFinding("extra_undocumented", key, "key is not documented in the contract"))
    findings.sort(key=lambda f: (f.key, f.kind))
    return ValidationReport(findings=tuple(findings))
