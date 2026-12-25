"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning a sorted list of :class:`EnvFinding`.

The ``.env.example`` format
---------------------------
- blank lines and lines starting with ``#`` are ignored;
- entries are ``KEY=value`` with an optional ``export`` prefix;
- values may be single- or double-quoted (double quotes understand ``\\"`` and
  ``\\\\`` escapes); unquoted values end at the first ``#`` preceded by
  whitespace;
- an inline comment may carry a type annotation, ``# type: int``, where the
  type is one of ``str`` (the default), ``int``, ``bool``, ``url`` or
  ``secret``, and the word ``optional`` to mark the key as not required
  (``# type: int, optional``).  Every other key is required.

Findings
--------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate mapping has a key the example does not document;
- ``type_mismatch``: a present value does not match its annotated type.

Masking
-------
Values of keys annotated ``secret`` or with a sensitive-looking name (tokens
such as ``PASSWORD``, ``TOKEN``, ``SECRET`` or ``KEY``) are replaced by
:data:`MASK` in every message, and values of undocumented keys never appear at
all.  Parse errors report line numbers, never line content.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "check_env_example",
    "format_findings",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "****"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_TOKENS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "COOKIE",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "SESSION",
        "SIGNATURE",
        "TOKEN",
    }
)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a secret value."""
    return any(token in _SENSITIVE_TOKENS for token in name.upper().split("_"))


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        index = 1
        while index < len(raw):
            char = raw[index]
            if quote == '"' and char == "\\" and index + 1 < len(raw):
                chars.append(raw[index + 1])
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        rest = raw[index + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), rest[1:]
    parts = re.split(r"(?:^|\s+)#", raw, maxsplit=1)
    return parts[0].strip(), parts[1] if len(parts) > 1 else ""


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name.

    Raises :class:`ValueError` for malformed lines, duplicate keys and unknown
    type annotations.
    """
    specs: dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(raw_value, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            default=value,
            line=lineno,
        )
    return specs


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[EnvFinding]:
    """Validate ``env`` against ``specs``; findings are sorted by key and kind."""
    findings: list[EnvFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    EnvFinding("missing", name, f"{name}: required key is missing")
                )
            continue
        value = env[name]
        if not _matches_type(value, spec.type):
            shown = MASK if spec.sensitive else repr(value)
            findings.append(
                EnvFinding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown}",
                )
            )
    for name in env:
        if name not in specs:
            findings.append(
                EnvFinding(
                    "extra", name, f"{name}: key is not documented in .env.example"
                )
            )
    return sorted(findings, key=lambda f: (f.key, f.kind))


def check_env_example(example_text: str, env: Mapping[str, str]) -> list[EnvFinding]:
    """Parse ``example_text`` and validate ``env`` against it."""
    return check_env_contract(parse_env_example(example_text), env)


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings as one ``kind: message`` line each."""
    if not findings:
        return "env contract OK"
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
