"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`;
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it and returns a sorted list of :class:`Diagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=VALUE``, optionally prefixed with ``export``.  Keys
  match ``[A-Za-z_][A-Za-z0-9_]*``; a key may only be declared once.
- Values may be single- or double-quoted.  Double-quoted values understand the
  escapes ``\\"``, ``\\\\`` and ``\\n``; single-quoted values are literal.  An
  unquoted value ends at a ``#`` preceded by whitespace.
- The inline comment after a value may carry an annotation:
  ``# type: int``, ``# type: bool``, ``# type: url`` or ``# type: secret``.
  Unannotated keys accept any string.  The word ``optional`` in the inline
  comment marks a key as optional; every other key is required.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number, never the value.

Diagnostics
-----------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate mapping holds a key the contract does not document;
- ``type_mismatch``: a documented key holds a value that does not match its
  annotated type.

Values of ``secret``-annotated keys and of keys with a sensitive-looking name
(``PASSWORD``, ``TOKEN``, ``API_KEY`` ...) are replaced by :data:`MASK` in every
diagnostic message, and diagnostics never store raw values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

MASK = "<masked>"
TYPES = ("str", "int", "bool", "url", "secret")
BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*(\w+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSW(?:OR)?D|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIAL|AUTH|COOKIE|SESSION|SALT",
    re.IGNORECASE,
)
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True, order=True)
class Diagnostic:
    """One contract violation; ``message`` never contains a sensitive value."""

    key: str
    kind: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(name))


def _parse_quoted(rest: str, lineno: int) -> tuple[str, str]:
    """Split a quoted value off ``rest``; return ``(value, remainder)``."""
    quote = rest[0]
    chars: list[str] = []
    i = 1
    while i < len(rest):
        ch = rest[i]
        if ch == quote:
            return "".join(chars), rest[i + 1 :]
        if quote == '"' and ch == "\\" and i + 1 < len(rest) and rest[i + 1] in _ESCAPES:
            chars.append(_ESCAPES[rest[i + 1]])
            i += 2
            continue
        chars.append(ch)
        i += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, inline_comment)`` for the text after ``=``."""
    stripped = rest.strip()
    if stripped[:1] in ("'", '"'):
        value, remainder = _parse_quoted(stripped, lineno)
        remainder = remainder.strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, remainder[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return stripped, ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(rest, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
            example=value,
        )
    return specs


def load_env_example(path: str | Path) -> dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def matches_type(value: str, var_type: str) -> bool:
    """Return whether ``value`` is a valid instance of ``var_type``."""
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def mask_value(name: str, value: str, var_type: str = "str") -> str:
    """Return ``value`` quoted for display, or :data:`MASK` if sensitive."""
    if var_type == "secret" or is_sensitive_name(name):
        return MASK
    return repr(value)


def check_env_contract(
    contract: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[Diagnostic]:
    """Validate ``env`` against ``contract``; return diagnostics sorted by key."""
    diagnostics: list[Diagnostic] = []
    for name, spec in contract.items():
        if name not in env:
            if spec.required:
                diagnostics.append(
                    Diagnostic(name, "missing", f"{name} is required but not set")
                )
            continue
        value = env[name]
        if not matches_type(value, spec.type):
            shown = mask_value(name, value, spec.type)
            diagnostics.append(
                Diagnostic(
                    name,
                    "type_mismatch",
                    f"{name} expected {spec.type}, got {shown}",
                )
            )
    for name in env:
        if name not in contract:
            diagnostics.append(
                Diagnostic(name, "extra", f"{name} is set but not documented")
            )
    return sorted(diagnostics)


def format_report(diagnostics: list[Diagnostic]) -> str:
    """Render diagnostics one per line, or ``OK`` when there are none."""
    if not diagnostics:
        return "OK"
    return "\n".join(str(d) for d in diagnostics)
