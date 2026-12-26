"""Check a runtime environment mapping against an ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file into an ``EnvContract``.
Each assignment line is ``KEY=value`` (an optional ``export `` prefix is allowed).
Values may be bare or quoted with single or double quotes, and a ``#`` comment may
follow the value. An inline ``# type: int|bool|url|secret`` comment annotates the
expected type. A key with an empty example value is required; a key with a
non-empty value is optional and that value is its documented default.

``validate_env(contract, candidate)`` compares a candidate mapping against the
contract and reports:

- ``missing``: a required key is absent or empty;
- ``extra``: a candidate key that the example does not document;
- ``type``: a value that does not match its annotated type.

Keys annotated ``secret`` or whose name looks sensitive (``PASSWORD``, ``API_KEY``,
``TOKEN``, ...) are masked: their values never appear in findings or in
``render_report`` output, which prints ``[MASKED]`` instead.

Only the Python standard library is used and results are deterministic. Findings
are sorted by key, then kind.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASKED",
    "TYPES",
    "EnvContract",
    "EnvContractError",
    "EnvEntry",
    "Finding",
    "ValidationReport",
    "is_sensitive_key",
    "parse_env_example",
    "render_report",
    "validate_env",
]

MASKED = "[MASKED]"
TYPES = frozenset({"int", "bool", "url", "secret"})

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as sensitive.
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

_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_ASSIGNMENT = re.compile(r"^(?:export\s+)?(?P<key>[^=\s]+)\s*=(?P<rest>.*)$")
_TYPE_ANNOTATION = re.compile(r"#\s*type\s*:\s*(?P<type>[A-Za-z]+)", re.IGNORECASE)
_INT = re.compile(r"^[+-]?\d+$")
_BOOL_TRUE = frozenset({"1", "true", "yes", "on"})
_BOOL_FALSE = frozenset({"0", "false", "no", "off"})


class EnvContractError(ValueError):
    """Raised when an ``.env.example`` file cannot be parsed."""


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
    def secret(self) -> bool:
        return self.type == "secret" or is_sensitive_key(self.key)


@dataclass(frozen=True)
class EnvContract:
    entries: tuple[EnvEntry, ...]

    def get(self, key: str) -> EnvEntry | None:
        for entry in self.entries:
            if entry.key == key:
                return entry
        return None

    @property
    def keys(self) -> frozenset[str]:
        return frozenset(entry.key for entry in self.entries)


@dataclass(frozen=True)
class Finding:
    kind: str  # "missing" | "extra" | "type"
    key: str
    message: str
    masked: bool = False


@dataclass(frozen=True)
class ValidationReport:
    findings: tuple[Finding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def of_kind(self, kind: str) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.kind == kind)


def is_sensitive_key(key: str) -> bool:
    """Return True when a key name looks like it holds a secret."""
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def _split_value(rest: str, line_no: int) -> tuple[str, str | None]:
    """Split the text after ``=`` into (value, type annotation or None)."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise EnvContractError(f"line {line_no}: unterminated quoted value")
        value = rest[1:end]
        tail = rest[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise EnvContractError(f"line {line_no}: unexpected text after quoted value")
        comment = tail
    else:
        hash_at = re.search(r"(?:^|\s)#", rest)
        if hash_at:
            value = rest[: hash_at.start()].strip()
            comment = rest[hash_at.start() :].strip()
        else:
            value = rest
            comment = ""

    annotation = None
    if comment:
        match = _TYPE_ANNOTATION.search(comment)
        if match:
            declared = match.group("type").lower()
            if declared not in TYPES:
                raise EnvContractError(f"line {line_no}: unknown type annotation {declared!r}")
            annotation = declared
    return value, annotation


def parse_env_example(text: str) -> EnvContract:
    """Parse ``.env.example`` text into an ``EnvContract``."""
    entries: list[EnvEntry] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT.match(line)
        if not match:
            raise EnvContractError(f"line {line_no}: expected KEY=value")
        key = match.group("key")
        if not _KEY.match(key):
            raise EnvContractError(f"line {line_no}: invalid key {key!r}")
        if key in seen:
            raise EnvContractError(f"line {line_no}: duplicate key {key!r}")
        seen.add(key)
        value, annotation = _split_value(match.group("rest"), line_no)
        entries.append(EnvEntry(key=key, default=value, type=annotation, line=line_no))
    return EnvContract(entries=tuple(entries))


def _type_problem(expected: str, value: str) -> str | None:
    """Return a description of why ``value`` fails ``expected``, or None when it passes."""
    if expected == "int":
        return None if _INT.match(value) else "expected an integer"
    if expected == "bool":
        return None if value.lower() in _BOOL_TRUE | _BOOL_FALSE else "expected a boolean"
    if expected == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return "expected a URL"
        return None if parts.scheme and parts.netloc else "expected a URL"
    if expected == "secret":
        return None if value else "expected a non-empty secret"
    return None


def validate_env(contract: EnvContract, candidate: Mapping[str, str]) -> ValidationReport:
    """Compare a candidate environment mapping against ``contract``."""
    findings: list[Finding] = []
    for entry in contract.entries:
        present = entry.key in candidate and candidate[entry.key] != ""
        if not present:
            if entry.required:
                findings.append(Finding("missing", entry.key, "required key is missing or empty"))
            continue
        value = candidate[entry.key]
        if entry.type is None:
            continue
        problem = _type_problem(entry.type, value)
        if problem is None:
            continue
        if entry.secret:
            findings.append(
                Finding("type", entry.key, f"{problem}; value {MASKED}", masked=True)
            )
        else:
            findings.append(
                Finding("type", entry.key, f"{problem}; got {value!r}", masked=False)
            )

    for key in sorted(set(candidate) - contract.keys):
        findings.append(Finding("extra", key, "key is not documented in the example"))

    findings.sort(key=lambda f: (f.key, f.kind))
    return ValidationReport(findings=tuple(findings))


def render_report(report: ValidationReport) -> str:
    """Render findings as text. Secret values are never included."""
    if report.ok:
        return "env contract: OK"
    lines = [f"env contract: {len(report.findings)} problem(s)"]
    for finding in report.findings:
        lines.append(f"  [{finding.kind}] {finding.key}: {finding.message}")
    return "\n".join(lines)
