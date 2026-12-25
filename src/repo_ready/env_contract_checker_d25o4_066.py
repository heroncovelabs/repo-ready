"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvSpec`;
:func:`check_env` compares a candidate mapping (for example ``os.environ``)
with those specs and returns a sorted list of :class:`EnvFinding`:

- ``missing``: a required key that the candidate does not define;
- ``extra``: a candidate key that the example does not document;
- ``type_mismatch``: a value that does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``'single quoted'`` (taken literally) or ``"double quoted"`` (``\\"``,
``\\\\`` and ``\\n`` escapes are decoded); a ``#`` inside quotes is part of
the value, while after a bare value it starts a comment only when preceded by
whitespace.  The trailing comment may carry annotations:

- ``type: int|bool|url|secret`` declares the value type (``int`` is an
  optionally signed integer, ``bool`` one of true/false/1/0/yes/no/on/off in
  any case, ``url`` needs a scheme and host, ``secret`` must be non-blank);
- the word ``optional`` marks the key as not required (keys are required by
  default).

For example ``PORT=8080  # type: int, optional``.  Malformed lines, duplicate
keys and unknown types raise :class:`ValueError`; the message names the line
number but never echoes the value.

Masking
-------
Values of keys annotated ``type: secret`` or whose name contains a sensitive
word (``SECRET``, ``PASSWORD``, ``TOKEN``, ``KEY``, ...) are rendered as
``****`` in every message, so raw secrets never reach diagnostic output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlparse

__all__ = [
    "EnvFinding",
    "EnvSpec",
    "MASK",
    "SUPPORTED_TYPES",
    "check_env",
    "check_env_contract",
    "format_findings",
    "is_sensitive",
    "parse_env_example",
]

MASK = "****"
SUPPORTED_TYPES = ("int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_WORDS = frozenset(
    {
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "TOKEN",
    }
)
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvSpec:
    """One documented key of a ``.env.example`` file."""

    key: str
    default: str
    type: Optional[str]
    required: bool
    line: int


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str


def is_sensitive(key: str, spec: Optional[EnvSpec] = None) -> bool:
    """Return whether values of ``key`` must be masked."""
    if spec is not None and spec.type == "secret":
        return True
    return any(word in _SENSITIVE_WORDS for word in key.upper().split("_"))


def _display(key: str, value: str, spec: Optional[EnvSpec]) -> str:
    return MASK if is_sensitive(key, spec) else repr(value)


def _parse_quoted(rest: str, lineno: int) -> Tuple[str, str]:
    """Split a quoted value from ``rest``; return ``(value, remainder)``."""
    quote = rest[0]
    chars: List[str] = []
    i = 1
    while i < len(rest):
        char = rest[i]
        if char == quote:
            return "".join(chars), rest[i + 1 :]
        if quote == '"' and char == "\\" and i + 1 < len(rest):
            nxt = rest[i + 1]
            chars.append(_ESCAPES.get(nxt, "\\" + nxt))
            i += 2
            continue
        chars.append(char)
        i += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _split_value(rest: str, lineno: int) -> Tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    stripped = rest.lstrip()
    if stripped[:1] in ("'", '"'):
        value, remainder = _parse_quoted(stripped, lineno)
        remainder = remainder.strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, remainder[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(rest, lineno)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else None
        if value_type is not None and value_type not in SUPPORTED_TYPES:
            raise ValueError(
                f"line {lineno}: unknown type {value_type!r} for {key}; "
                f"expected one of {', '.join(SUPPORTED_TYPES)}"
            )
        specs[key] = EnvSpec(
            key=key,
            default=value,
            type=value_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=lineno,
        )
    return specs


def _matches_type(value: str, value_type: Optional[str]) -> bool:
    if value_type == "int":
        return _INT_RE.match(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if value_type == "url":
        parsed = urlparse(value.strip())
        return bool(parsed.scheme and parsed.netloc)
    if value_type == "secret":
        return value.strip() != ""
    return True


def check_env(specs: Mapping[str, EnvSpec], env: Mapping[str, str]) -> List[EnvFinding]:
    """Validate ``env`` against ``specs``; findings are sorted by key, then kind."""
    findings: List[EnvFinding] = []
    for key, spec in specs.items():
        if key not in env:
            if spec.required:
                findings.append(
                    EnvFinding("missing", key, f"{key}: required key is missing")
                )
            continue
        value = env[key]
        if not _matches_type(value, spec.type):
            findings.append(
                EnvFinding(
                    "type_mismatch",
                    key,
                    f"{key}: expected {spec.type}, got {_display(key, value, spec)}",
                )
            )
    for key in env:
        if key not in specs:
            findings.append(
                EnvFinding(
                    "extra",
                    key,
                    f"{key}: undocumented key (value {_display(key, env[key], None)})",
                )
            )
    return sorted(findings, key=lambda finding: (finding.key, finding.kind))


def check_env_contract(example_text: str, env: Mapping[str, str]) -> List[EnvFinding]:
    """Parse ``example_text`` and validate ``env`` against it."""
    return check_env(parse_env_example(example_text), env)


def format_findings(findings: List[EnvFinding]) -> str:
    """Render findings as one ``[kind] message`` line each."""
    if not findings:
        return "env contract OK"
    return "\n".join(f"[{finding.kind}] {finding.message}" for finding in findings)
