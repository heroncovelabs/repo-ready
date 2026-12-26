"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of
:class:`EnvVarSpec`; :func:`check_env_contract` validates a candidate mapping
(for example ``os.environ``) against it and returns a sorted list of
:class:`EnvDiagnostic`; :func:`format_diagnostics` renders them as text.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=value``, optionally prefixed with ``export``.
  Keys must match ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, single-quoted (taken literally) or double-quoted
  (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes are decoded).  For unquoted
  values a ``#`` preceded by whitespace starts an inline comment.
- An inline comment may carry ``type: int``, ``type: bool``, ``type: url``,
  ``type: secret`` or ``type: str`` (the default), and the word ``optional``
  to mark the key as not required.  Every key is required unless so marked.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number.

Diagnostics
-----------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a documented key's value does not match its type.

Diagnostics are sorted by key, then kind.  Values of keys annotated
``type: secret`` or with a sensitive-looking name (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` in every message, so raw
secrets never reach diagnostic output.  ``extra`` diagnostics never include a
value at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "********"
SUPPORTED_TYPES = ("bool", "int", "secret", "str", "url")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"^(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_URL_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_SENSITIVE_TOKENS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "COOKIE",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "SECRETS",
        "SESSION",
        "TOKEN",
    }
)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = ""
    line: int = 0

    @property
    def is_secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` never holds a raw secret value."""

    kind: str
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential.

    The name is split on ``_`` and matched case-insensitively against tokens
    such as ``PASSWORD``, ``SECRET``, ``TOKEN`` or ``KEY``.
    """
    return any(token in _SENSITIVE_TOKENS for token in name.upper().split("_"))


def mask_value(value: str) -> str:
    """Return a fixed mask that leaks neither the content nor the length."""
    return MASK


def _split_value(rest: str, line_no: int) -> "tuple[str, str]":
    """Split the text after ``=`` into its value and inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: List[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if char == quote:
                break
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                nxt = rest[index + 1]
                chars.append(_DOUBLE_QUOTE_ESCAPES.get(nxt, "\\" + nxt))
                index += 2
                continue
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        trailing = rest[index + 1 :]
        stripped = trailing.strip()
        if stripped and not (stripped.startswith("#") and trailing[:1].isspace()):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), stripped[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=value")
        key = match.group("key")
        if not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {line_no}: invalid key {key!r}")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        default, comment = _split_value(match.group("rest"), line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {line_no}: unsupported type {var_type!r} for {key!r}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            default=default,
            line=line_no,
        )
    return specs


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(_URL_SCHEME_RE.fullmatch(parts.scheme) and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> List[EnvDiagnostic]:
    """Validate ``candidate`` against ``specs`` and return sorted diagnostics.

    Raises :class:`TypeError` if a candidate value is not a string.
    """
    diagnostics: List[EnvDiagnostic] = []
    for key, value in candidate.items():
        if not isinstance(value, str):
            raise TypeError(f"value for {key!r} must be a string")
        spec = specs.get(key)
        if spec is None:
            diagnostics.append(
                EnvDiagnostic("extra", key, f"{key}: not documented in .env.example")
            )
        elif not _matches_type(value, spec.type):
            shown = mask_value(value) if spec.is_secret else repr(value)
            diagnostics.append(
                EnvDiagnostic(
                    "type_mismatch", key, f"{key}: expected {spec.type}, got {shown}"
                )
            )
    for key, spec in specs.items():
        if spec.required and key not in candidate:
            diagnostics.append(
                EnvDiagnostic("missing", key, f"{key}: required ({spec.type}) but not set")
            )
    return sorted(diagnostics, key=lambda d: (d.key, d.kind))


def format_diagnostics(diagnostics: Sequence[EnvDiagnostic]) -> str:
    """Render diagnostics one per line as ``[kind] message``."""
    if not diagnostics:
        return "env contract OK"
    return "\n".join(f"[{d.kind}] {d.message}" for d in diagnostics)
