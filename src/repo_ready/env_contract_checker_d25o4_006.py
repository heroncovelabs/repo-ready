"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same, sorted diagnostics.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``"double quoted"`` (``\\"`` and ``\\\\`` escapes are honoured) or
``'single quoted'`` (taken literally).  A trailing comment starts with ``#``
after a quoted value, or with a ``#`` that begins a bare value or follows
whitespace in it, and may carry annotations::

    PORT=8080            # type: int
    DEBUG="false"        # type: bool
    DATABASE_URL=        # type: url
    API_TOKEN=changeme   # type: secret
    LOG_LEVEL=info       # optional

Supported types are ``str`` (the default), ``int``, ``bool``, ``url`` and
``secret``.  Every key is required unless its comment contains ``optional``.
Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number only, never the line text.

Masking
-------
Values of ``secret``-annotated keys and of keys whose name looks sensitive
(``PASSWORD``, ``TOKEN``, ``SECRET``, ``API_KEY``, ...) are rendered as
``****`` in every diagnostic.  Any other value that contains one of those
sensitive values is masked as well, so raw secrets never reach the output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "load_env_example",
    "parse_env_example",
]

MASK = "****"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_ASSIGNMENT_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME_RE = re.compile(
    r"(PASSWORD|PASSWD|PASSPHRASE|SECRET|TOKEN|API_?KEY|PRIVATE_?KEY|"
    r"ACCESS_?KEY|CREDENTIAL|AUTH|_KEY$|^KEY$|_PWD$|SALT)",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*$")
_MAX_SHOWN_VALUE = 60


@dataclass(frozen=True)
class EnvVarSpec:
    """One key documented in a ``.env.example`` file."""

    key: str
    type: str = "str"
    required: bool = True
    default: str = ""
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """A contract violation; ``message`` never holds a raw sensitive value."""

    code: str  # "missing", "extra" or "type_mismatch"
    key: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {"code": self.code, "key": self.key, "message": self.message}


def is_sensitive_name(key: str) -> bool:
    """Return whether ``key`` looks like it names a credential."""
    return bool(_SENSITIVE_NAME_RE.search(key))


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT_RE.match(line)
        if match is None:
            raise ValueError(f"line {number}: expected KEY=value")
        key = match.group(1)
        if key in specs:
            raise ValueError(f"line {number}: duplicate key {key}")
        value, comment = _split_value(match.group(2).strip(), number)
        specs[key] = EnvVarSpec(
            key=key,
            type=_parse_type(comment, number),
            required=not _OPTIONAL_RE.search(comment),
            default=value,
            line=number,
        )
    return specs


def load_env_example(path: "str | Path") -> Dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> List[EnvDiagnostic]:
    """Validate ``candidate`` against ``specs``; return sorted diagnostics."""
    for key, value in candidate.items():
        if not isinstance(value, str):
            raise TypeError(f"value for {key} must be a string")

    secrets = _sensitive_values(specs, candidate)
    diagnostics: List[EnvDiagnostic] = []
    for key, spec in specs.items():
        if key not in candidate:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic("missing", key, f"{key}: required key is missing")
                )
            continue
        value = candidate[key]
        if not _matches_type(value, spec.type):
            shown = _render(value, spec.sensitive, secrets)
            diagnostics.append(
                EnvDiagnostic(
                    "type_mismatch",
                    key,
                    f"{key}: expected {spec.type}, got {shown}",
                )
            )
    for key in candidate:
        if key not in specs:
            shown = _render(candidate[key], is_sensitive_name(key), secrets)
            diagnostics.append(
                EnvDiagnostic(
                    "extra", key, f"{key}: undocumented key (value {shown})"
                )
            )
    return sorted(diagnostics, key=lambda d: (d.code, d.key))


def format_diagnostics(diagnostics: List[EnvDiagnostic]) -> str:
    """Render diagnostics as one ``[code] message`` line each."""
    if not diagnostics:
        return "env contract OK"
    return "\n".join(f"[{d.code}] {d.message}" for d in diagnostics)


def _split_value(rest: str, number: int) -> Tuple[str, str]:
    """Split the text after ``=`` into its value and trailing comment."""
    if rest[:1] in ('"', "'"):
        quote = rest[0]
        chars: List[str] = []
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
        remainder = rest[index + 1 :].strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return "".join(chars), remainder[1:]
    comment_at = _bare_comment_start(rest)
    if comment_at is None:
        return rest, ""
    return rest[:comment_at].rstrip(), rest[comment_at + 1 :]


def _bare_comment_start(rest: str) -> Optional[int]:
    for index, char in enumerate(rest):
        if char == "#" and (index == 0 or rest[index - 1].isspace()):
            return index
    return None


def _parse_type(comment: str, number: int) -> str:
    match = _TYPE_RE.search(comment)
    if match is None:
        return "str"
    declared = match.group(1).lower()
    if declared not in SUPPORTED_TYPES:
        raise ValueError(f"line {number}: unsupported type {declared!r}")
    return declared


def _matches_type(value: str, declared: str) -> bool:
    if declared == "int":
        return bool(_INT_RE.match(value.strip()))
    if declared == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if declared == "url":
        return _is_url(value)
    if declared == "secret":
        return value != ""
    return True


def _is_url(value: str) -> bool:
    if not value or any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(_URL_SCHEME_RE.match(parts.scheme)) and bool(parts.netloc)


def _sensitive_values(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> List[str]:
    values = []
    for key, value in candidate.items():
        spec = specs.get(key)
        sensitive = spec.sensitive if spec is not None else is_sensitive_name(key)
        if sensitive and value:
            values.append(value)
    return values


def _render(value: str, sensitive: bool, secrets: List[str]) -> str:
    if sensitive or any(secret in value for secret in secrets):
        return MASK
    if len(value) > _MAX_SHOWN_VALUE:
        value = value[:_MAX_SHOWN_VALUE] + "..."
    return repr(value)
