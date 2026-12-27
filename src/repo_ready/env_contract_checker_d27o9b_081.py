"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file and returns an
``EnvContract``. Supported syntax:

- blank lines and ``#`` comment lines are ignored;
- an optional ``export `` prefix, and ``KEY=value`` assignments;
- single- or double-quoted values (with ``\\"``, ``\\'`` and ``\\\\`` escapes);
- an inline comment after the value, which may carry a type annotation
  ``# type: int|bool|url|secret``.

A key whose documented value is empty is *required*; a key with a non-empty
documented value is optional. Keys annotated ``secret``, and keys whose name
looks sensitive (``PASSWORD``, ``API_TOKEN``, ``CLIENT_SECRET``, ...), are
sensitive: every value of theirs is replaced by ``MASK`` in diagnostics.

``validate_env(contract, candidate)`` compares a mapping (for example
``os.environ``) against the contract and reports missing required keys,
extra undocumented keys and type mismatches. ``render_report`` formats the
result. Output is sorted and deterministic, and raw values of sensitive keys
never appear in any finding or rendered text.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "EnvContract",
    "EnvContractError",
    "EnvEntry",
    "Finding",
    "ContractReport",
    "is_sensitive_key",
    "mask_value",
    "parse_env_example",
    "render_report",
    "validate_env",
]

MASK = "********"
TYPES = frozenset({"int", "bool", "url", "secret"})

# Compacted (lower-cased, alphanumeric-only) key-name fragments that mark a key as sensitive.
_SENSITIVE_FRAGMENTS = (
    "accesskey",
    "apikey",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ASSIGN_RE = re.compile(r"^(?:export\s+)?(?P<key>[^=\s]+)\s*=(?P<rest>.*)$")
_TYPE_RE = re.compile(r"(?<![\w-])type:\s*(?P<type>[A-Za-z]+)\b", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvContractError(ValueError):
    """Raised for a malformed ``.env.example``. Messages never include values."""


@dataclass(frozen=True)
class EnvEntry:
    key: str
    default: str
    type: str | None
    line: int

    @property
    def required(self) -> bool:
        return self.default == ""

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_key(self.key)


@dataclass(frozen=True)
class EnvContract:
    entries: Mapping[str, EnvEntry] = field(default_factory=dict)

    def keys(self) -> list[str]:
        return sorted(self.entries)


@dataclass(frozen=True)
class Finding:
    kind: str  # "missing", "extra" or "type"
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    findings: tuple[Finding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings


def is_sensitive_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(key: str, value: str, sensitive: bool | None = None) -> str:
    """Return ``value`` for display, or ``MASK`` when the key is sensitive."""
    if sensitive is None:
        sensitive = is_sensitive_key(key)
    return MASK if sensitive else repr(value)


def _parse_value(raw: str, lineno: int) -> tuple[str, str | None]:
    """Split the right-hand side of an assignment into (value, inline comment)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        i = 1
        while i < len(raw):
            ch = raw[i]
            if ch == "\\" and i + 1 < len(raw) and raw[i + 1] in (quote, "\\"):
                chars.append(raw[i + 1])
                i += 2
                continue
            if ch == quote:
                break
            chars.append(ch)
            i += 1
        else:
            raise EnvContractError(f"line {lineno}: unterminated quoted value")
        trailing = raw[i + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise EnvContractError(f"line {lineno}: unexpected text after quoted value")
        comment = trailing[1:] if trailing else None
        return "".join(chars), comment
    match = re.search(r"(?:^|\s)#", raw)
    if match:
        return raw[: match.start()].strip(), raw[match.end() :]
    return raw, None


def parse_env_example(text: str) -> EnvContract:
    """Parse ``.env.example`` text into an ``EnvContract``."""
    entries: dict[str, EnvEntry] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGN_RE.match(stripped)
        if match is None:
            raise EnvContractError(f"line {lineno}: expected KEY=VALUE")
        key = match.group("key")
        if not _KEY_RE.match(key):
            raise EnvContractError(f"line {lineno}: invalid key name")
        if key in entries:
            raise EnvContractError(f"line {lineno}: duplicate key {key}")
        value, comment = _parse_value(match.group("rest"), lineno)
        type_name: str | None = None
        if comment is not None:
            type_match = _TYPE_RE.search(comment)
            if type_match is not None:
                type_name = type_match.group("type").lower()
                if type_name not in TYPES:
                    raise EnvContractError(f"line {lineno}: unknown type annotation {type_name!r}")
        entries[key] = EnvEntry(key=key, default=value, type=type_name, line=lineno)
    return EnvContract(entries=entries)


def _type_error(entry: EnvEntry, value: str) -> str | None:
    """Return a description of the type mismatch, or None if the value conforms."""
    kind = entry.type
    if kind is None or kind == "secret":
        return None
    if kind == "int":
        return None if _INT_RE.match(value) else "expected an integer"
    if kind == "bool":
        return None if value.strip().lower() in _BOOL_VALUES else "expected a boolean"
    if kind == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return "expected a URL"
        ok = parts.scheme.lower() in ("http", "https", "postgres", "postgresql", "redis", "amqp", "sqlite") and bool(
            parts.netloc or parts.path
        )
        return None if ok and " " not in value else "expected a URL"
    return None


def validate_env(contract: EnvContract, candidate: Mapping[str, str]) -> ContractReport:
    """Compare a runtime mapping with the contract. Findings are sorted by key."""
    findings: list[Finding] = []
    for key in sorted(contract.entries):
        entry = contract.entries[key]
        value = candidate.get(key)
        if value is None or (value == "" and entry.required):
            if entry.required:
                findings.append(Finding("missing", key, f"required key {key} is missing or empty"))
            continue
        if value == "":
            continue
        problem = _type_error(entry, value)
        if problem is None and entry.type == "secret" and not value.strip():
            problem = "expected a non-empty secret"
        if problem is not None:
            # Values with embedded credentials ("user:pass@host") are masked too.
            shown = mask_value(key, value, entry.sensitive or "@" in value)
            findings.append(Finding("type", key, f"{key} has type {entry.type}: {problem} (got {shown})"))
    for key in sorted(candidate):
        if key not in contract.entries:
            findings.append(Finding("extra", key, f"undocumented key {key} is not in the contract"))
    return ContractReport(findings=tuple(findings))


def render_report(report: ContractReport) -> str:
    """Render a report as text. Raw sensitive values are never included."""
    if report.ok:
        return "env contract OK\n"
    lines = [f"env contract: {len(report.findings)} problem(s)"]
    lines.extend(f"  [{f.kind}] {f.message}" for f in report.findings)
    return "\n".join(lines) + "\n"
