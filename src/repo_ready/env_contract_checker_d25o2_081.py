"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` validates a candidate mapping (for example
``dict(os.environ)``) against it, returning a sorted list of
:class:`EnvFinding`:

- ``missing``: a required documented key is absent from the candidate;
- ``extra``: the candidate holds a key the example does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
single-quoted (taken literally) or double-quoted (``\\"``, ``\\\\`` and
``\\n`` escapes are understood).  In a bare value, a ``#`` at its start or
preceded by whitespace starts an inline comment; inside quotes it is part of
the value.

An inline comment may carry an annotation::

    PORT=8000            # type: int
    DEBUG=false          # type: bool optional
    API_URL="https://x"  # type: url
    API_TOKEN=           # type: secret

Supported types are ``int``, ``bool``, ``url``, ``secret`` and ``str`` (the
default when no type is given).  Every documented key is required unless its
inline comment contains the word ``optional``.  Malformed lines, unknown types,
unterminated quotes and duplicate keys raise :class:`ValueError` naming the
line number.

Masking
-------
Diagnostics never contain the raw value of a key annotated ``secret`` or whose
name contains a sensitive word (``PASSWORD``, ``TOKEN``, ``KEY``, ``SECRET``
...); such values are rendered as :data:`MASK`.  Other values are shown with
:func:`repr`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "********"
SUPPORTED_TYPES = ("int", "bool", "url", "secret", "str")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_WORDS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    example: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """A single contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether any ``_``-separated word of ``name`` is sensitive."""
    return any(word in _SENSITIVE_WORDS for word in name.upper().split("_"))


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.match(name):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name!r}")
        value, comment = _split_value(rest.strip(), lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {name!r}")
        specs[name] = EnvVarSpec(
            name=name,
            example=value,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
        )
    return specs


def _split_value(rest: str, lineno: int) -> "tuple[str, str]":
    """Split the text after ``=`` into the value and its inline comment."""
    if rest[:1] == "'":
        end = rest.find("'", 1)
        if end < 0:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        return rest[1:end], _trailing_comment(rest[end + 1 :], lineno)
    if rest[:1] == '"':
        chars: List[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if char == "\\" and rest[index + 1 : index + 2] in _DOUBLE_QUOTE_ESCAPES:
                chars.append(_DOUBLE_QUOTE_ESCAPES[rest[index + 1]])
                index += 2
                continue
            if char == '"':
                return "".join(chars), _trailing_comment(rest[index + 1 :], lineno)
            chars.append(char)
            index += 1
        raise ValueError(f"line {lineno}: unterminated quoted value")
    match = re.search(r"(^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _trailing_comment(tail: str, lineno: int) -> str:
    tail = tail.strip()
    if tail and not tail.startswith("#"):
        raise ValueError(f"line {lineno}: unexpected text after quoted value")
    return tail[1:]


def _type_error(var_type: str, value: str) -> Optional[str]:
    """Return why ``value`` is not a valid ``var_type``, or ``None``."""
    if var_type == "int" and not _INT_RE.match(value.strip()):
        return "expected an integer"
    if var_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected a boolean (true/false/1/0/yes/no/on/off)"
    if var_type == "url":
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.netloc:
            return "expected a URL with scheme and host"
    if var_type == "secret" and not value:
        return "expected a non-empty secret"
    return None


def _render(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> List[EnvFinding]:
    """Validate ``env`` against ``specs``; findings are sorted by key and kind."""
    findings: List[EnvFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    EnvFinding("missing", name, f"required {spec.type} key is not set")
                )
            continue
        value = env[name]
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = _render(value, spec.sensitive)
            findings.append(
                EnvFinding("type_mismatch", name, f"{reason}, got {shown}")
            )
    for name in env:
        if name not in specs:
            shown = _render(env[name], is_sensitive_name(name))
            findings.append(
                EnvFinding("extra", name, f"undocumented key (value {shown})")
            )
    return sorted(findings, key=lambda finding: (finding.key, finding.kind))


def format_findings(findings: List[EnvFinding]) -> str:
    """Render findings one per line, or ``"ok"`` when there are none."""
    if not findings:
        return "ok"
    return "\n".join(str(finding) for finding in findings)
