"""Deterministic ``.env.example`` versus runtime environment contract checker.

``parse_env_example`` reads the text of a ``.env.example`` file.  Supported
syntax:

- blank lines and full-line ``#`` comments are ignored;
- an optional ``export `` prefix is accepted;
- values may be bare, ``'single'`` or ``"double"`` quoted;
- an inline annotation ``# type: int|bool|url|secret`` after the value sets the
  expected type of the key (``secret`` marks it as secret);
- a key with an empty value is *required*; a key with a value has a default.

``validate_candidate`` compares a candidate mapping (for example
``os.environ``) against the parsed spec and reports missing required keys,
extra undocumented keys and type mismatches.

Secrets are never disclosed: a key annotated ``# type: secret`` or whose name
looks sensitive (``PASSWORD``, ``SECRET``, ``TOKEN``, ``API_KEY``, ...) is
masked in every diagnostic.  Diagnostics never contain raw values of such keys.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping, Optional
from urllib.parse import urlparse

TYPES = ("int", "bool", "url", "secret")
MASK = "***"

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_RE = re.compile(r"#\s*type:\s*(\w+)", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"(^|_)(PASSWORD|PASSWD|SECRET|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIALS?|AUTH)(_|$)",
    re.IGNORECASE,
)
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvContractError(ValueError):
    """Raised when a ``.env.example`` file is malformed."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from a ``.env.example`` file."""

    key: str
    default: str
    type_name: Optional[str]
    line: int

    @property
    def required(self) -> bool:
        return self.default == ""

    @property
    def secret(self) -> bool:
        return self.type_name == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class Finding:
    """A single contract violation.  ``message`` never contains masked values."""

    kind: str  # "missing" | "extra" | "type"
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    findings: tuple

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(f"{f.kind.upper()} {f.key}: {f.message}" for f in self.findings)


def is_sensitive_name(key: str) -> bool:
    """Return True when the key name looks like it holds a secret."""
    return _SENSITIVE_RE.search(key) is not None


def mask_value(spec_or_key, value: str) -> str:
    """Return ``MASK`` for secret keys, otherwise the value unchanged."""
    if isinstance(spec_or_key, EnvSpec):
        secret = spec_or_key.secret
        key = spec_or_key.key
    else:
        key = str(spec_or_key)
        secret = is_sensitive_name(key)
    return MASK if secret else value


def _parse_value(raw: str, lineno: int) -> tuple:
    """Split the right-hand side into ``(value, tail_comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise EnvContractError(f"line {lineno}: unterminated quoted value")
        value = raw[1:end]
        tail = raw[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise EnvContractError(f"line {lineno}: unexpected text after quoted value")
        return value, tail
    idx = raw.find(" #")
    if idx == -1 and raw.startswith("#"):
        return "", raw
    if idx == -1:
        return raw, ""
    return raw[:idx].strip(), raw[idx + 1 :].strip()


def parse_env_example(text: str) -> tuple:
    """Parse ``.env.example`` text into a tuple of :class:`EnvSpec`.

    Raises :class:`EnvContractError` on malformed lines, unknown type
    annotations or duplicate keys.
    """
    specs = []
    seen = set()
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        if "=" not in stripped:
            raise EnvContractError(f"line {lineno}: expected KEY=VALUE")
        key, _, rhs = stripped.partition("=")
        key = key.strip()
        if not _KEY_RE.match(key):
            raise EnvContractError(f"line {lineno}: invalid key {key!r}")
        if key in seen:
            raise EnvContractError(f"line {lineno}: duplicate key {key}")
        seen.add(key)
        value, tail = _parse_value(rhs, lineno)
        type_name = None
        match = _TYPE_RE.search(tail)
        if match:
            type_name = match.group(1).lower()
            if type_name not in TYPES:
                raise EnvContractError(
                    f"line {lineno}: unknown type annotation {match.group(1)!r}"
                )
        specs.append(EnvSpec(key=key, default=value, type_name=type_name, line=lineno))
    return tuple(specs)


def _type_ok(type_name: str, value: str) -> bool:
    if type_name == "int":
        return re.fullmatch(r"[+-]?\d+", value) is not None
    if type_name == "bool":
        return value.lower() in _BOOL_VALUES
    if type_name == "url":
        parsed = urlparse(value)
        return bool(parsed.scheme) and bool(parsed.netloc)
    return True  # "secret" accepts any non-empty value


def validate_candidate(
    specs: tuple, candidate: Mapping[str, Optional[str]]
) -> EnvContractReport:
    """Compare ``candidate`` against ``specs`` and return a report.

    ``None`` and empty strings count as absent for required keys.  Values of
    secret or sensitive keys are never placed in findings.
    """
    findings = []
    documented = {spec.key for spec in specs}

    for spec in specs:
        value = candidate.get(spec.key)
        if spec.required and not value:
            findings.append(
                Finding("missing", spec.key, "required key is missing or empty")
            )

    for spec in specs:
        value = candidate.get(spec.key)
        if not value or spec.type_name is None or spec.type_name == "secret":
            continue
        if not _type_ok(spec.type_name, value):
            shown = mask_value(spec, repr(value))
            findings.append(
                Finding(
                    "type",
                    spec.key,
                    f"expected {spec.type_name}, got {shown}",
                )
            )

    for key in sorted(candidate):
        if key not in documented:
            findings.append(Finding("extra", key, "key is not documented in .env.example"))

    return EnvContractReport(findings=tuple(findings))
