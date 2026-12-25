"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always yield the same
sorted diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=value``, optionally prefixed with ``export``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes).
- An inline comment follows the value (after whitespace for unquoted values).
  It may carry a type annotation ``# type: int|bool|url|secret|str`` and the
  word ``optional``, e.g. ``PORT=8080  # type: int, optional``.  Keys without
  an annotation are of type ``str``; keys are required unless marked optional.

Malformed lines, invalid key names, duplicate keys and unknown types raise
:class:`ValueError` with the offending line number.

Masking
-------
Values of ``secret``-annotated keys and of keys whose name contains a sensitive
word (``SECRET``, ``PASSWORD``, ``TOKEN``, ``KEY``, ...) are replaced with
:data:`MASK` in every diagnostic.  Missing and extra key diagnostics never
include a value at all.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

MASK = "***"

TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([^=\s]+)\s*=(.*)")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_URL_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_WORDS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PWD",
    "TOKEN",
    "KEY",
    "CREDENTIAL",
    "AUTH",
    "PRIVATE",
    "SALT",
    "COOKIE",
    "SESSION",
)
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """A contract violation; ``message`` never contains a sensitive value."""

    kind: str  # "missing", "extra" or "type_mismatch"
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` contains a word that suggests a secret value."""
    upper = name.upper()
    return any(word in upper for word in _SENSITIVE_WORDS)


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    rest = rest.strip()
    if rest[:1] in ('"', "'"):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if char == quote:
                break
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                index += 1
                chars.append(_ESCAPES.get(rest[index], "\\" + rest[index]))
            else:
                chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        remainder = rest[index + 1 :].strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), remainder[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def parse_env_example(text: str) -> tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order."""
    specs: list[EnvVarSpec] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=value")
        name, rest = match.groups()
        if not _KEY_RE.fullmatch(name):
            raise ValueError(f"line {lineno}: invalid key name {name!r}")
        if name in seen:
            raise ValueError(f"line {lineno}: duplicate key {name!r}")
        seen.add(name)
        value, comment = _split_value(rest, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r}")
        specs.append(
            EnvVarSpec(
                name=name,
                type=var_type,
                required=_OPTIONAL_RE.search(comment) is None,
                line=lineno,
                example=value,
            )
        )
    return tuple(specs)


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(_URL_SCHEME_RE.fullmatch(parts.scheme) and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def check_env_contract(
    contract: str | tuple[EnvVarSpec, ...],
    candidate: Mapping[str, str],
) -> list[Diagnostic]:
    """Validate ``candidate`` against ``contract`` (specs or example text).

    Returns diagnostics sorted by key, then kind.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    documented = {spec.name: spec for spec in specs}
    diagnostics: list[Diagnostic] = []
    for spec in specs:
        if spec.name not in candidate:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", spec.name, f"{spec.name}: required key is missing")
                )
            continue
        value = candidate[spec.name]
        if not _matches_type(value, spec.type):
            shown = MASK if spec.sensitive else repr(value)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    spec.name,
                    f"{spec.name}: expected {spec.type}, got {shown}",
                )
            )
    for name in candidate:
        if name not in documented:
            diagnostics.append(
                Diagnostic("extra", name, f"{name}: key is not documented in .env.example")
            )
    return sorted(diagnostics, key=lambda diag: (diag.key, diag.kind))


def format_diagnostics(diagnostics: list[Diagnostic]) -> str:
    """Render diagnostics as one ``kind: message`` line each."""
    return "\n".join(f"{diag.kind}: {diag.message}" for diag in diagnostics)
