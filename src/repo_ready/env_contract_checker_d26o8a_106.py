"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvSpec`,
and :func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it, returning a sorted list of :class:`Diagnostic`:

- ``missing``: a required documented key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
single-quoted (taken literally) or double-quoted (``\\"``, ``\\\\`` and
``\\n`` escapes are honoured); a ``#`` inside quotes is part of the value.
An inline comment starts at a ``#`` that follows whitespace (or the ``=``) of a
bare value, or anywhere after the closing quote of a quoted value.  The inline
comment may carry:

- a type annotation ``type: int|bool|url|secret`` (one of the four);
- the word ``optional``, which makes the key optional; keys are required
  otherwise.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number.

Masking
-------
Diagnostics never contain a raw value of a ``secret``-annotated key or of a key
whose name looks sensitive (a ``_``-separated part such as ``PASSWORD``,
``TOKEN``, ``SECRET`` or ``KEY``); such values are rendered as ``***``.
Extra keys are reported by name only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "Diagnostic",
    "EnvSpec",
    "check_env_contract",
    "format_report",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "***"
SUPPORTED_TYPES = ("int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype:\s*([A-Za-z_]\w*)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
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
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvSpec:
    """One documented key of a ``.env.example`` file."""

    key: str
    default: str
    type: Optional[str]
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class Diagnostic:
    """A single contract violation; ``message`` never holds a raw secret."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


def is_sensitive_name(key: str) -> bool:
    """Return whether ``key`` names a value that must be masked."""
    return any(part in _SENSITIVE_PARTS for part in key.upper().split("_"))


def parse_env_example(text: str) -> Dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvSpec] = {}
    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {number}: expected KEY=value")
        if not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {number}: invalid key {key!r}")
        if key in specs:
            raise ValueError(f"line {number}: duplicate key {key!r}")
        value, comment = _split_value(rest.strip(), number)
        specs[key] = EnvSpec(
            key=key,
            default=value,
            type=_parse_type(comment, number),
            required=not _OPTIONAL_RE.search(comment),
            line=number,
        )
    return specs


def _split_value(rest: str, number: int) -> Tuple[str, str]:
    """Split the text after ``=`` into its value and inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: List[str] = []
        index = 1
        while index < len(rest) and rest[index] != quote:
            char = rest[index]
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                escaped = rest[index + 1]
                char = _DOUBLE_QUOTE_ESCAPES.get(escaped, "\\" + escaped)
                index += 1
            chars.append(char)
            index += 1
        if index >= len(rest):
            raise ValueError(f"line {number}: unterminated quoted value")
        tail = rest[index + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return "".join(chars), tail[1:].strip()
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].strip(), rest[match.end() :].strip()


def _parse_type(comment: str, number: int) -> Optional[str]:
    match = _TYPE_RE.search(comment)
    if match is None:
        return None
    declared = match.group(1).lower()
    if declared not in SUPPORTED_TYPES:
        raise ValueError(f"line {number}: unknown type {match.group(1)!r}")
    return declared


def _matches_type(value: str, declared: Optional[str]) -> bool:
    if declared == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if declared == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if declared == "url":
        if not value or any(char.isspace() for char in value):
            return False
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if declared == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvSpec], env: Mapping[str, str]
) -> List[Diagnostic]:
    """Validate ``env`` against ``specs``; diagnostics are sorted by key, code."""
    diagnostics: List[Diagnostic] = []
    for key, spec in specs.items():
        if key not in env:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", key, "required key is not set")
                )
            continue
        value = env[key]
        if not isinstance(value, str):
            raise TypeError(f"value of {key!r} must be a string")
        if not _matches_type(value, spec.type):
            shown = MASK if spec.sensitive else repr(value)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch", key, f"expected {spec.type}, got {shown}"
                )
            )
    for key in env:
        if key not in specs:
            diagnostics.append(
                Diagnostic("extra", key, "key is not documented in .env.example")
            )
    return sorted(diagnostics, key=lambda d: (d.key, d.code))


def format_report(diagnostics: List[Diagnostic]) -> str:
    """Render diagnostics one per line, or ``OK`` when there are none."""
    if not diagnostics:
        return "OK"
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
