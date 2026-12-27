"""Check a runtime environment mapping against an ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file into ``EnvSpec``
entries. Supported syntax:

- full-line comments (``# ...``) and blank lines;
- ``KEY=value``, optional ``export `` prefix;
- single- or double-quoted values (no escape processing), with an optional
  trailing comment after the closing quote;
- unquoted values with an inline comment introduced by whitespace and ``#``;
- inline annotations in a comment: ``# type: int|bool|url|secret`` and
  ``# required``.

A key is *required* when it carries the ``required`` annotation or has an empty
default. ``type: secret`` marks a key as secret.

``validate_env(specs, candidate)`` compares a candidate mapping against the
contract and reports missing required keys, extra undocumented keys and type
mismatches.

Masking: values of secret-annotated keys and of sensitive-named keys (for
example ``*_TOKEN``, ``*_PASSWORD``, ``*_SECRET``) are never rendered. In
fact no raw candidate value is ever rendered: diagnostics describe a
mismatch in words only. Parse errors report line numbers, never line text.

Only the Python standard library is used and output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "EnvContractError",
    "EnvIssue",
    "EnvReport",
    "EnvSpec",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "render_report",
    "validate_env",
]

MASK = "********"

VALID_TYPES = frozenset({"int", "bool", "url", "secret"})

# Compacted (lower-cased, alphanumeric-only) key fragments that mark a name as sensitive.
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
_INT_RE = re.compile(r"^[+-]?\d+$")
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_TYPE_ANNOTATION_RE = re.compile(r"\btype\s*:\s*(\S*)", re.IGNORECASE)
_REQUIRED_RE = re.compile(r"\brequired\b", re.IGNORECASE)
_INLINE_COMMENT_RE = re.compile(r"\s#")


class EnvContractError(ValueError):
    """Raised when an ``.env.example`` file cannot be parsed."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from an ``.env.example`` file."""

    key: str
    default: str
    type: str | None
    required: bool
    secret: bool
    line: int


@dataclass(frozen=True)
class EnvIssue:
    """A single contract violation. ``kind`` is ``missing``, ``extra`` or ``type``."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvReport:
    """Result of validating a candidate mapping against a contract."""

    issues: tuple[EnvIssue, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.issues

    def of_kind(self, kind: str) -> tuple[EnvIssue, ...]:
        return tuple(issue for issue in self.issues if issue.kind == kind)


def is_sensitive_name(key: str) -> bool:
    """Return True when a key name looks like it holds a secret."""
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(key: str, value: str | None, *, secret: bool = False) -> str:
    """Return ``value`` unchanged for ordinary keys, or ``MASK`` for secret/sensitive ones."""
    if value is None:
        return ""
    if secret or is_sensitive_name(key):
        return MASK
    return value


def _parse_comment(comment: str, lineno: int) -> tuple[str | None, bool]:
    """Return (declared type, required flag) from an inline comment."""
    declared: str | None = None
    match = _TYPE_ANNOTATION_RE.search(comment)
    if match:
        declared = match.group(1).lower()
        if declared not in VALID_TYPES:
            raise EnvContractError(f"line {lineno}: unknown type annotation")
    required = bool(_REQUIRED_RE.search(comment))
    return declared, required


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the right-hand side into (value, comment)."""
    stripped = raw.strip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        end = stripped.find(quote, 1)
        if end == -1:
            raise EnvContractError(f"line {lineno}: unterminated quoted value")
        value = stripped[1:end]
        rest = stripped[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvContractError(f"line {lineno}: unexpected text after quoted value")
        return value, rest[1:] if rest else ""
    if stripped.startswith("#"):
        return "", stripped[1:]
    parts = _INLINE_COMMENT_RE.split(stripped, maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1]
    return stripped, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into a mapping of key -> ``EnvSpec``.

    Raises ``EnvContractError`` (with a line number, never the line text) on
    malformed lines, unknown type annotations, or duplicate keys.
    """
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        name, sep, raw = stripped.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.match(name):
            raise EnvContractError(f"line {lineno}: malformed assignment")
        if name in specs:
            raise EnvContractError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(raw, lineno)
        declared, annotated_required = _parse_comment(comment, lineno)
        specs[name] = EnvSpec(
            key=name,
            default=value,
            type=declared,
            required=annotated_required or value == "",
            secret=declared == "secret",
            line=lineno,
        )
    return specs


def _type_error(declared: str) -> str:
    if declared == "int":
        return "expected an integer"
    if declared == "bool":
        return "expected a boolean (true/false/1/0/yes/no/on/off)"
    if declared == "url":
        return "expected an absolute URL with a scheme and host"
    return "expected a non-empty secret"


def _matches_type(declared: str, value: str) -> bool:
    if declared == "int":
        return bool(_INT_RE.match(value))
    if declared == "bool":
        return value.lower() in _BOOL_VALUES
    if declared == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(_SCHEME_RE.match(parts.scheme)) and bool(parts.netloc)
    if declared == "secret":
        return value != ""
    return True


def validate_env(specs: Mapping[str, EnvSpec], candidate: Mapping[str, str]) -> EnvReport:
    """Compare ``candidate`` against the contract ``specs``.

    - ``missing``: a required key is absent or empty in the candidate;
    - ``extra``: a candidate key is not documented in the contract;
    - ``type``: a non-empty candidate value does not match the declared type.

    Diagnostics never include raw candidate values or documented defaults.
    Issues are sorted by key then kind so output is deterministic.
    """
    issues: list[EnvIssue] = []
    for key in sorted(specs):
        spec = specs[key]
        value = candidate.get(key)
        if value is None or value == "":
            if spec.required:
                issues.append(EnvIssue("missing", key, "required key is missing or empty"))
            continue
        if spec.type is not None and not _matches_type(spec.type, value):
            issues.append(EnvIssue("type", key, f"{_type_error(spec.type)} (value withheld)"))
    for key in sorted(set(candidate) - set(specs)):
        issues.append(EnvIssue("extra", key, "key is not documented in the env example"))
    issues.sort(key=lambda issue: (issue.key, issue.kind))
    return EnvReport(tuple(issues))


def render_report(report: EnvReport) -> str:
    """Render a report as deterministic text. Raw values never appear."""
    if report.ok:
        return "env contract: ok\n"
    lines = [f"env contract: {len(report.issues)} issue(s)"]
    lines.extend(f"  {issue.kind}: {issue.key}: {issue.message}" for issue in report.issues)
    return "\n".join(lines) + "\n"
