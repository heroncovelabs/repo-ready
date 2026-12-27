"""Check a runtime environment mapping against an ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file and returns a mapping
of key name to :class:`EnvSpec`. Supported syntax:

- blank lines and full-line comments (``# ...``);
- an optional ``export`` prefix, ``KEY=value`` pairs, and quoted values
  (single or double quotes);
- an inline type annotation in a trailing comment, ``# type: int|bool|url|secret``.
  A key is required unless its trailing comment contains the word ``optional``.

``validate_env(spec, candidate)`` compares a candidate mapping (for example
``os.environ``) with the contract and reports missing required keys, extra
undocumented keys, and type mismatches. Findings are sorted, so the output is
deterministic.

A value is *sensitive* when its key name looks secret (``TOKEN``, ``PASSWORD``,
``API_KEY``, ...) or when its annotation is ``# type: secret``. The type check
still applies to sensitive keys, but their values are never printed: every
diagnostic shows ``MASK`` instead. Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "ENV_TYPES",
    "EnvExampleError",
    "EnvSpec",
    "Finding",
    "ContractReport",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "validate_env",
    "render_report",
]

MASK = "****"
ENV_TYPES = frozenset({"int", "bool", "url", "secret"})

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as sensitive.
_SENSITIVE_FRAGMENTS = ("accesskey", "apikey", "credential", "passwd", "password", "privatekey", "secret", "token")

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_TYPE_ANNOTATION_RE = re.compile(r"^type\s*:\s*(\S+)\s*$", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvExampleError(ValueError):
    """Raised when an ``.env.example`` file cannot be parsed."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from ``.env.example``.

    ``type`` is one of ``str``, ``int``, ``bool``, ``url``. ``secret`` is True
    for sensitive names and for ``# type: secret`` annotations. The example
    value is kept only for the caller's use and is never printed by this module.
    """

    key: str
    type: str = "str"
    required: bool = True
    secret: bool = False
    example: str = ""


@dataclass(frozen=True)
class Finding:
    """A single contract violation. ``display`` is the masked value, if one applies."""

    kind: str  # "missing", "extra" or "type"
    key: str
    message: str
    display: str | None = None


@dataclass(frozen=True)
class ContractReport:
    findings: tuple[Finding, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.findings

    def of_kind(self, kind: str) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.kind == kind)


def is_sensitive_name(key: str) -> bool:
    """Return True when a key name looks like it holds a secret."""
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(value: str | None) -> str:
    """Return the fixed mask for a sensitive value. Length is never revealed."""
    return MASK


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, trailing comment or '')."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise EnvExampleError(f"line {lineno}: unterminated quoted value")
        value = raw[1:end]
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {lineno}: unexpected text after quoted value")
        return value, rest[1:].strip() if rest else ""
    hash_at = re.search(r"(?:^|\s)#", raw)
    if hash_at is None:
        return raw, ""
    value = raw[: hash_at.start()].strip()
    comment = raw[hash_at.end() :].strip()
    return value, comment


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into a mapping of key name to :class:`EnvSpec`."""
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            raise EnvExampleError(f"line {lineno}: expected KEY=value, got {line.strip()!r}")
        if key in specs:
            raise EnvExampleError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(raw, lineno)

        annotation = None
        optional = False
        if comment:
            match = _TYPE_ANNOTATION_RE.match(comment)
            if match:
                annotation = match.group(1).lower()
                if annotation not in ENV_TYPES:
                    raise EnvExampleError(f"line {lineno}: unknown type annotation {annotation!r}")
            optional = bool(_OPTIONAL_RE.search(comment))

        secret = is_sensitive_name(key) or annotation == "secret"
        env_type = annotation if annotation in ("int", "bool", "url") else "str"
        specs[key] = EnvSpec(
            key=key,
            type=env_type,
            required=not optional,
            secret=secret,
            example=value,
        )
    return specs


def _check_type(spec: EnvSpec, value: str) -> bool:
    if spec.type == "int":
        return bool(_INT_RE.match(value.strip()))
    if spec.type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if spec.type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme) and bool(parts.netloc)
    return True


def validate_env(spec: Mapping[str, EnvSpec], candidate: Mapping[str, str]) -> ContractReport:
    """Compare ``candidate`` with the contract ``spec``.

    - missing: a required key is absent or empty;
    - extra: a candidate key is not documented in the contract;
    - type: a present, non-empty value does not match the documented type.
    """
    findings: list[Finding] = []
    for key in sorted(spec):
        entry = spec[key]
        raw = candidate.get(key)
        if raw is None or raw.strip() == "":
            if entry.required:
                findings.append(Finding("missing", key, f"required key {key} is missing or empty"))
            continue
        if not _check_type(entry, raw):
            display = mask_value(raw) if entry.secret else raw
            findings.append(
                Finding(
                    "type",
                    key,
                    f"{key} expected type {entry.type}",
                    display=display,
                )
            )
    for key in sorted(candidate):
        if key not in spec:
            display = mask_value(candidate[key]) if is_sensitive_name(key) else None
            findings.append(Finding("extra", key, f"{key} is not documented in .env.example", display=display))
    return ContractReport(tuple(findings))


def render_report(report: ContractReport) -> str:
    """Render a report as text. Sensitive values are already masked in findings."""
    if report.ok:
        return "env contract: OK"
    lines = [f"env contract: {len(report.findings)} problem(s)"]
    for finding in report.findings:
        suffix = f" (value: {finding.display})" if finding.display is not None else ""
        lines.append(f"- [{finding.kind}] {finding.message}{suffix}")
    return "\n".join(lines)
