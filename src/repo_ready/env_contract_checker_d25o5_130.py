"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same diagnostics in the same order.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=VALUE``, optionally prefixed with ``export``.  Keys
  must match ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- Values may be unquoted, single-quoted (taken literally) or double-quoted
  (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes are honoured).
- An inline comment follows the value: after the closing quote of a quoted
  value, or after whitespace for an unquoted one (``URL=http://h/#a`` keeps
  its ``#``).  The comment may carry a type annotation, ``# type: int``, with
  one of ``int``, ``bool``, ``url`` or ``secret``, and the word ``optional``
  to mark the key as not required (``# type: int, optional``).

Validation
----------
:func:`validate_env` compares a candidate mapping with the parsed contract and
returns :class:`EnvDiagnostic` records of kind ``missing`` (a required key is
absent), ``extra`` (a key the contract does not document) and
``type_mismatch`` (a value that does not fit its annotated type), sorted by
key and then kind.

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name looks
sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY`` ...).  Sensitive values are
replaced by :data:`MASK` in every diagnostic message, and passwords embedded
in URLs (``scheme://user:pass@host``) are masked as well, so raw secrets never
reach diagnostic output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit

MASK = "***"
SUPPORTED_TYPES = frozenset({"str", "int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_NAME_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIAL|AUTH|SESSION|COOKIE|SALT|SIGNATURE",
    re.IGNORECASE,
)
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    default: str = ""
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` never contains a sensitive value."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return _SENSITIVE_NAME_RE.search(name) is not None


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` safe for display: fully masked if ``sensitive``,
    otherwise with any URL password masked."""
    if sensitive:
        return MASK
    return _mask_url_password(value)


def _mask_url_password(value: str) -> str:
    match = re.match(r"([A-Za-z][A-Za-z0-9+.\-]*://[^:/@\s]*):([^@/\s]*)@", value)
    if match is None:
        return value
    return f"{match.group(1)}:{MASK}@{value[match.end():]}"


def _parse_double_quoted(rest: str, line_no: int) -> tuple[str, str]:
    chars: list[str] = []
    i = 1
    while i < len(rest):
        char = rest[i]
        if char == "\\" and i + 1 < len(rest):
            nxt = rest[i + 1]
            chars.append(_ESCAPES.get(nxt, "\\" + nxt))
            i += 2
            continue
        if char == '"':
            return "".join(chars), rest[i + 1 :]
        chars.append(char)
        i += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    rest = rest.strip()
    if rest.startswith('"'):
        value, tail = _parse_double_quoted(rest, line_no)
    elif rest.startswith("'"):
        end = rest.find("'", 1)
        if end == -1:
            raise ValueError(f"line {line_no}: unterminated single-quoted value")
        value, tail = rest[1:end], rest[end + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", rest)
        if match is None:
            return rest, ""
        return rest[: match.start()].rstrip(), rest[match.end() :]
    tail = tail.strip()
    if tail and not tail.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value")
    return value, tail[1:]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises :class:`ValueError` for malformed lines, duplicate keys and unknown
    type annotations.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or _KEY_RE.fullmatch(key) is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        value, comment = _split_value(rest, line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            default=value,
            required=_OPTIONAL_RE.search(comment) is None,
            line=line_no,
        )
    return specs


def _type_error(var_type: str, value: str) -> str | None:
    """Return why ``value`` does not fit ``var_type``, or ``None`` if it does."""
    if var_type == "int" and _INT_RE.fullmatch(value.strip()) is None:
        return "expected an integer"
    if var_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected a boolean (true/false/1/0/yes/no/on/off)"
    if var_type == "url":
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.netloc:
            return "expected a URL with scheme and host"
    if var_type == "secret" and not value.strip():
        return "expected a non-empty secret"
    return None


def validate_env(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Validate ``candidate`` against ``specs``; return sorted diagnostics."""
    diagnostics: list[EnvDiagnostic] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic("missing", name, f"{name} is required but not set")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be a string")
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = mask_value(value, spec.sensitive)
            diagnostics.append(
                EnvDiagnostic(
                    "type_mismatch",
                    name,
                    f"{name}: {reason} ({spec.type}), got {shown!r}",
                )
            )
    for name in candidate:
        if name not in specs:
            shown = mask_value(str(candidate[name]), is_sensitive_name(name))
            diagnostics.append(
                EnvDiagnostic(
                    "extra",
                    name,
                    f"{name} is not documented in .env.example (value {shown!r})",
                )
            )
    diagnostics.sort(key=lambda d: (d.key, d.kind))
    return diagnostics


def check_env_contract(
    example_text: str, candidate: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Parse ``example_text`` and validate ``candidate`` against it."""
    return validate_env(parse_env_example(example_text), candidate)


def format_report(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics as plain text, one per line."""
    if not diagnostics:
        return "env contract OK"
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
