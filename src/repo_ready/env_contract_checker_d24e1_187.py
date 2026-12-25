"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvSpec`;
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it and returns a sorted list of :class:`EnvFinding`:

- ``missing_key``: a required key that the candidate does not define;
- ``undocumented_key``: a candidate key that the contract does not document;
- ``type_mismatch``: a value that does not match the annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``'single quoted'`` (taken literally) or ``"double quoted"`` (``\\"``,
``\\\\`` and ``\\n`` escapes).  A ``#`` that follows a quoted value, or follows
whitespace in a bare value, starts an inline comment, which may carry:

- ``type: int|bool|url|secret|str`` (default ``str``);
- the word ``optional``, which marks the key as not required.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number.

Masking
-------
Values of keys annotated ``type: secret`` or whose name contains a sensitive
word (``SECRET``, ``PASSWORD``, ``TOKEN``, ``KEY``, ...) are replaced with
``***`` in every diagnostic, so raw values never appear in findings or reports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple
from urllib.parse import urlsplit

__all__ = [
    "EnvFinding",
    "EnvSpec",
    "MASK",
    "check_env_contract",
    "format_findings",
    "is_sensitive",
    "parse_env_example",
]

MASK = "***"
TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_WORDS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)
BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvSpec:
    """One documented key of a ``.env.example`` file."""

    key: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive(self.key)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``message`` never contains a sensitive value."""

    code: str
    key: str
    message: str


def is_sensitive(key: str) -> bool:
    """Return whether ``key`` names a value that must be masked."""
    return any(word in SENSITIVE_WORDS for word in key.upper().split("_"))


def _split_value(raw: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    raw = raw.lstrip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: List[str] = []
        index = 1
        while index < len(raw):
            char = raw[index]
            if char == quote:
                break
            if quote == '"' and char == "\\" and index + 1 < len(raw):
                index += 1
                chars.append(_ESCAPES.get(raw[index], "\\" + raw[index]))
            else:
                chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        rest = raw[index + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), rest[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvSpec]:
    """Parse ``.env.example`` text into an ordered ``{key: EnvSpec}`` mapping."""
    specs: Dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(raw, lineno)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {value_type!r} for {key}")
        specs[key] = EnvSpec(
            key=key,
            default=value,
            type=value_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=lineno,
        )
    return specs


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT_RE.match(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in BOOL_VALUES
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvSpec], candidate: Mapping[str, str]
) -> List[EnvFinding]:
    """Validate ``candidate`` against ``specs``; findings are sorted by key and code."""
    findings: List[EnvFinding] = []
    for key, spec in specs.items():
        if key not in candidate:
            if spec.required:
                findings.append(
                    EnvFinding("missing_key", key, f"{key}: required key is missing")
                )
            continue
        value = candidate[key]
        if not isinstance(value, str):
            raise TypeError(f"{key}: value must be a string")
        if not _matches_type(value, spec.type):
            shown = MASK if spec.sensitive else repr(value)
            findings.append(
                EnvFinding(
                    "type_mismatch",
                    key,
                    f"{key}: expected {spec.type}, got {shown}",
                )
            )
    for key in candidate:
        if key not in specs:
            findings.append(
                EnvFinding(
                    "undocumented_key",
                    key,
                    f"{key}: key is not documented in .env.example",
                )
            )
    return sorted(findings, key=lambda finding: (finding.key, finding.code))


def format_findings(findings: List[EnvFinding]) -> str:
    """Render findings as one ``code: message`` line each."""
    if not findings:
        return "env contract OK"
    return "\n".join(f"{finding.code}: {finding.message}" for finding in findings)
