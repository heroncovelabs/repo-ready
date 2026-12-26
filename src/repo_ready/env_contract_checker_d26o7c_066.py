"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a sorted list of :class:`Diagnostic`:

- ``missing``: a required key that the candidate does not define;
- ``extra``: a candidate key that the example does not document;
- ``type_mismatch``: a value that does not match the declared type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``"double quoted"`` (supporting ``\\"`` and ``\\\\`` escapes) or ``'single
quoted'`` (taken literally).  A ``#`` preceded by whitespace after a bare value,
or anything after the closing quote of a quoted value, starts an inline
comment.  The inline comment may carry annotations:

- ``type: int``, ``type: bool``, ``type: url``, ``type: secret`` (or
  ``type: str``, the default) declares the value type;
- ``optional`` marks the key as not required; every other key is required.

Example: ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url, optional``.
Malformed lines, invalid key names, duplicate keys and unknown types raise
:class:`ValueError` naming the line number only, never the line content.

Masking
-------
Diagnostics never contain raw values of keys that are annotated
``type: secret`` or whose name looks sensitive (a ``_``-separated part such as
``PASSWORD``, ``TOKEN``, ``SECRET`` or ``KEY``); those are rendered as
:data:`MASK`.  Other values that are URLs have their userinfo redacted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

MASK = "********"

SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_SENSITIVE_PARTS = frozenset(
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
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` is already masked."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return any(part in _SENSITIVE_PARTS for part in name.upper().split("_"))


def _parse_quoted(rest: str, lineno: int) -> Tuple[str, str]:
    quote = rest[0]
    chars: List[str] = []
    i = 1
    while i < len(rest):
        char = rest[i]
        if quote == '"' and char == "\\" and i + 1 < len(rest):
            chars.append(rest[i + 1])
            i += 2
            continue
        if char == quote:
            return "".join(chars), rest[i + 1 :]
        chars.append(char)
        i += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _split_value(rest: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    rest = rest.strip()
    if rest[:1] in ('"', "'"):
        value, tail = _parse_quoted(rest, lineno)
        tail = tail.strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, tail[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match:
        return rest[: match.start()].rstrip(), rest[match.end() :]
    return rest, ""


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
        if not sep:
            raise ValueError(f"line {lineno}: expected KEY=value")
        if not _KEY_RE.fullmatch(name):
            raise ValueError(f"line {lineno}: invalid key name")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(rest, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {name}")
        specs[name] = EnvVarSpec(
            name=name,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
            default=value,
        )
    return specs


def _is_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(parts.scheme and parts.netloc)


def _matches_type(var_type: str, value: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        return _is_url(value.strip())
    if var_type == "secret":
        return bool(value)
    return True


def _redact_userinfo(value: str) -> str:
    return re.sub(r"(://)[^/@\s]*@", r"\1" + MASK + "@", value)


def mask_value(name: str, value: str, spec: Optional[EnvVarSpec] = None) -> str:
    """Return ``value`` as safe to show in a diagnostic for key ``name``."""
    if (spec is not None and spec.type == "secret") or is_sensitive_name(name):
        return MASK
    return repr(_redact_userinfo(value))


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> List[Diagnostic]:
    """Validate ``env`` against ``specs``; diagnostics are sorted by key and code."""
    diagnostics: List[Diagnostic] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", name, f"{name} is required but not set")
                )
            continue
        value = env[name]
        if not _matches_type(spec.type, value):
            shown = mask_value(name, value, spec)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    name,
                    f"{name} expected {spec.type}, got {shown}",
                )
            )
    for name in env:
        if name not in specs:
            shown = mask_value(name, env[name])
            diagnostics.append(
                Diagnostic(
                    "extra",
                    name,
                    f"{name} is not documented in .env.example (value {shown})",
                )
            )
    return sorted(diagnostics, key=lambda d: (d.key, d.code))


def format_diagnostics(diagnostics: List[Diagnostic]) -> str:
    """Render diagnostics one per line, or ``OK`` when there are none."""
    if not diagnostics:
        return "OK"
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
