"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) against it, returning a sorted list of :class:`Diagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=value``, optionally prefixed with ``export``.  Keys must
  match ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (supporting ``\\"``, ``\\\\``, ``\\n`` and ``\\t``).
- An inline comment follows ``#`` (after whitespace for unquoted values).  It
  may carry a type annotation, ``# type: int``, where the type is one of
  ``int``, ``bool``, ``url`` or ``secret``, and the word ``optional`` to mark
  the key as not required: ``# type: int, optional``.  Keys without a type
  annotation accept any string.

Malformed lines raise :class:`ValueError` naming the line number and key, never
the value.

Diagnostics
-----------
- ``missing_key``: a required key absent from the candidate mapping;
- ``extra_key``: a candidate key the contract does not document;
- ``type_mismatch``: a value that does not satisfy the declared type.

Values of keys annotated ``secret`` or with a sensitive-looking name (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` before they enter a
diagnostic, so raw secrets never appear in messages or formatted output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional
from urllib.parse import urlsplit

MASK = "****"
TYPES = ("int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_SENSITIVE_TOKENS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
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
_SENSITIVE_SUBSTRINGS = ("SECRET", "PASSWORD", "TOKEN", "APIKEY")
_CODE_ORDER = {"missing_key": 0, "extra_key": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    default: str
    type: Optional[str]
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never contains a raw secret."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    upper = name.upper()
    if any(part in _SENSITIVE_TOKENS for part in upper.split("_")):
        return True
    return any(fragment in upper for fragment in _SENSITIVE_SUBSTRINGS)


def _parse_double_quoted(rest: str, line_no: int, key: str) -> tuple:
    chars: List[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == '"':
            return "".join(chars), rest[index + 1 :]
        if char == "\\" and index + 1 < len(rest):
            nxt = rest[index + 1]
            chars.append(_ESCAPES.get(nxt, "\\" + nxt))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated quoted value for {key}")


def _split_value(rest: str, line_no: int, key: str) -> tuple:
    """Return ``(value, comment)`` for the text after ``=``."""
    if rest.startswith('"'):
        value, remainder = _parse_double_quoted(rest, line_no, key)
    elif rest.startswith("'"):
        end = rest.find("'", 1)
        if end == -1:
            raise ValueError(f"line {line_no}: unterminated quoted value for {key}")
        value, remainder = rest[1:end], rest[end + 1 :]
    else:
        match = re.search(r"(^|\s)#", rest)
        if match is None:
            return rest.strip(), ""
        return rest[: match.start()].strip(), rest[match.end() :]
    remainder = remainder.strip()
    if remainder and not remainder.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value for {key}")
    return value, remainder[1:]


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {line_no}: expected KEY=value")
        if not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {line_no}: invalid key {key!r}")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        value, comment = _split_value(rest.lstrip(), line_no, key)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else None
        if var_type is not None and var_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            default=value,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=line_no,
        )
    return specs


def _matches_type(value: str, var_type: Optional[str]) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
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


def display_value(spec: EnvVarSpec, value: str) -> str:
    """Return ``value`` as it may appear in diagnostics (masked if sensitive)."""
    return MASK if spec.sensitive else repr(value)


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> List[Diagnostic]:
    """Validate ``env`` against ``specs``; return diagnostics sorted by key."""
    diagnostics: List[Diagnostic] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing_key", name, "required key is not set")
                )
            continue
        value = env[name]
        if not _matches_type(value, spec.type):
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    name,
                    f"expected {spec.type}, got {display_value(spec, value)}",
                )
            )
    for name in env:
        if name not in specs:
            diagnostics.append(
                Diagnostic("extra_key", name, "key is not documented in .env.example")
            )
    diagnostics.sort(key=lambda d: (d.key, _CODE_ORDER[d.code]))
    return diagnostics


def format_diagnostics(diagnostics: List[Diagnostic]) -> str:
    """Render diagnostics one per line; an empty list renders as ``OK``."""
    if not diagnostics:
        return "OK"
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
