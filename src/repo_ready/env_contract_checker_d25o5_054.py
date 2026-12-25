"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvEntry`;
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it and returns a sorted tuple of :class:`Diagnostic`:

- ``missing``: a required key that the candidate does not define;
- ``extra``: a candidate key that the contract does not document;
- ``type_mismatch``: a value that does not satisfy the declared type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``"double quoted"`` (backslash escapes ``\\"`` and ``\\\\``) or ``'single
quoted'`` (literal); a ``#`` inside quotes is part of the value.  An inline
comment starts with ``#`` after the value (preceded by whitespace for bare
values) and may carry annotations::

    PORT=8080            # type: int
    DEBUG=false          # type: bool, optional
    API_URL="https://example.invalid"  # type: url
    DB_PASSWORD=         # type: secret

Supported types are ``str`` (the default), ``int``, ``bool``, ``url`` and
``secret``.  Every key is required unless its comment contains the word
``optional``.  Malformed lines, unknown types and duplicate keys raise
:class:`ValueError` naming the line number.

Masking
-------
Values of ``secret``-typed keys and of keys whose name looks sensitive
(``PASSWORD``, ``SECRET``, ``TOKEN``, ``API_KEY``, ``PRIVATE_KEY`` and similar)
are replaced by ``***`` in every diagnostic message, so raw values never appear
in output.  Defaults read from the example file are kept out of ``repr``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping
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
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_ASSIGNMENT_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"PASSWORD|PASSWD|PASSPHRASE|SECRET|TOKEN|CREDENTIAL|PRIVATE|API_?KEY"
    r"|ACCESS_?KEY|AUTH|(?:^|_)KEY$|(?:^|_)PWD$",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` contract."""

    key: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True, order=True)
class Diagnostic:
    """A contract violation; ``message`` never contains a sensitive value."""

    key: str
    kind: str
    message: str


def is_sensitive_name(key: str) -> bool:
    """Return whether ``key`` looks like it names a credential."""
    return bool(_SENSITIVE_RE.search(key))


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order."""
    entries: dict[str, EnvEntry] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT_RE.fullmatch(line)
        if match is None:
            raise ValueError(f"line {number}: expected KEY=value")
        key, rest = match.groups()
        if key in entries:
            raise ValueError(f"line {number}: duplicate key {key}")
        value, comment = _split_value(rest, number)
        type_name, required = _parse_annotation(comment, number)
        entries[key] = EnvEntry(key, type_name, required, value, number)
    return entries


def check_env_contract(
    contract: Mapping[str, EnvEntry], candidate: Mapping[str, str]
) -> tuple[Diagnostic, ...]:
    """Validate ``candidate`` against ``contract``; return sorted diagnostics."""
    diagnostics: list[Diagnostic] = []
    for key, entry in contract.items():
        if key not in candidate:
            if entry.required:
                diagnostics.append(
                    Diagnostic(key, "missing", f"{key}: required key is missing")
                )
            continue
        value = _require_str(key, candidate[key])
        if not _matches_type(entry.type, value):
            shown = _display(value, entry.sensitive)
            diagnostics.append(
                Diagnostic(
                    key,
                    "type_mismatch",
                    f"{key}: expected {entry.type}, got {shown}",
                )
            )
    for key in candidate:
        if key not in contract:
            value = _require_str(key, candidate[key])
            shown = _display(value, is_sensitive_name(key))
            diagnostics.append(
                Diagnostic(key, "extra", f"{key}: undocumented key (value {shown})")
            )
    return tuple(sorted(diagnostics))


def format_diagnostics(diagnostics: tuple[Diagnostic, ...]) -> str:
    """Render diagnostics as one ``[kind] message`` line each."""
    return "\n".join(f"[{d.kind}] {d.message}" for d in diagnostics)


def _split_value(rest: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into the unquoted value and its comment."""
    stripped = rest.lstrip()
    if stripped[:1] in ("'", '"'):
        rest = stripped
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                chars.append(rest[index + 1])
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {number}: unterminated quoted value")
        tail = rest[index + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return "".join(chars), tail[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def _parse_annotation(comment: str, number: int) -> tuple[str, bool]:
    match = _TYPE_RE.search(comment)
    type_name = match.group(1).lower() if match else "str"
    if type_name not in SUPPORTED_TYPES:
        raise ValueError(f"line {number}: unknown type {match.group(1)!r}")
    return type_name, not _OPTIONAL_RE.search(comment)


def _matches_type(type_name: str, value: str) -> bool:
    if type_name == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        if not value or any(char.isspace() for char in value):
            return False
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def _require_str(key: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{key}: value must be a string, not {type(value).__name__}")
    return value


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)
