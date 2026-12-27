"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvEntry` declarations, and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning a sorted tuple of :class:`Diagnostic`.

The ``.env.example`` format
---------------------------
- blank lines and lines starting with ``#`` are ignored;
- ``KEY=value`` declares a key, optionally prefixed with ``export``;
- values may be single-quoted (literal) or double-quoted (``\\"``, ``\\\\``
  and ``\\n`` escapes); a ``#`` inside quotes is part of the value;
- an unquoted value ends at a ``#`` preceded by whitespace, which starts an
  inline comment;
- an inline comment may carry ``type: int|bool|url|secret|str`` (default
  ``str``) and the word ``optional``; every other key is required.

Diagnostics
-----------
- ``missing``: a required key absent from the candidate mapping;
- ``extra``: a candidate key the contract does not document;
- ``type_mismatch``: a value that does not match the declared type.

Values of ``secret`` keys and of keys with a sensitive name (containing a
``SECRET``, ``PASSWORD``, ``TOKEN``, ``KEY``... segment) are replaced by
:data:`MASK` before they enter any diagnostic, so raw values never appear in
messages, reprs or :func:`format_diagnostics` output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "Diagnostic",
    "EnvEntry",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "***"
SUPPORTED_TYPES = ("bool", "int", "secret", "str", "url")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_SEGMENTS = frozenset(
    {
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
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvEntry:
    """One key declared in a ``.env.example`` file."""

    key: str
    example: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never holds a raw sensitive value."""

    code: str
    key: str
    message: str


def is_sensitive_name(key: str) -> bool:
    """Return whether an underscore-separated segment of ``key`` looks secret."""
    return any(segment in _SENSITIVE_SEGMENTS for segment in key.upper().split("_"))


def parse_env_example(text: str) -> Dict[str, EnvEntry]:
    """Parse ``.env.example`` text into declarations keyed by name.

    Raises :class:`ValueError` (with the line number, never the line content)
    for malformed lines, invalid or duplicate keys and unknown types.
    """
    entries: Dict[str, EnvEntry] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            raise ValueError(f"line {number}: expected KEY=value")
        if key in entries:
            raise ValueError(f"line {number}: duplicate key {key}")
        value, comment = _split_value(rest.strip(), number)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {number}: unknown type {value_type!r} for {key}")
        entries[key] = EnvEntry(
            key=key,
            example=value,
            type=value_type,
            required=not _OPTIONAL_RE.search(comment),
            line=number,
        )
    return entries


def _split_value(rest: str, number: int) -> Tuple[str, str]:
    """Split the text after ``=`` into its value and inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars = []
        index = 1
        while index < len(rest) and rest[index] != quote:
            char = rest[index]
            if quote == '"' and char == "\\" and rest[index + 1 : index + 2] in _ESCAPES:
                index += 1
                char = _ESCAPES[rest[index]]
            chars.append(char)
            index += 1
        if index >= len(rest):
            raise ValueError(f"line {number}: unterminated quoted value")
        tail = rest[index + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return "".join(chars), tail[1:]
    match = re.search(r"(^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return bool(_INT_RE.match(value.strip()))
    if value_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme) and bool(parts.netloc)
    if value_type == "secret":
        return value != ""
    return True


def _display(entry: EnvEntry, value: str) -> str:
    return MASK if entry.sensitive else repr(value)


def check_env_contract(
    contract: Mapping[str, EnvEntry], env: Mapping[str, str]
) -> Tuple[Diagnostic, ...]:
    """Validate ``env`` against ``contract``; diagnostics sorted by key and code."""
    diagnostics = []
    for key, entry in contract.items():
        value: Optional[str] = env.get(key)
        if value is None:
            if entry.required:
                diagnostics.append(
                    Diagnostic("missing", key, f"{key}: required key is missing")
                )
        elif not _matches_type(value, entry.type):
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    key,
                    f"{key}: expected {entry.type}, got {_display(entry, value)}",
                )
            )
    for key in env:
        if key not in contract:
            diagnostics.append(
                Diagnostic("extra", key, f"{key}: key is not documented in .env.example")
            )
    return tuple(sorted(diagnostics, key=lambda d: (d.key, d.code)))


def format_diagnostics(diagnostics: Tuple[Diagnostic, ...]) -> str:
    """Render diagnostics one per line as ``code: message``."""
    if not diagnostics:
        return "ok: environment matches .env.example"
    return "\n".join(f"{d.code}: {d.message}" for d in diagnostics)
