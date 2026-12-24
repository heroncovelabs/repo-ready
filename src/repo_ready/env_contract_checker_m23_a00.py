"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvSpec` entries, and
:func:`check_env_contract` compares a candidate mapping (such as
``os.environ``) with them, returning a sorted list of :class:`EnvDiagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value`` with an optional ``export`` prefix.  Keys must match
  ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be single- or double-quoted; a ``#`` inside quotes is part of the
  value.  For unquoted values, `` #`` starts an inline comment.
- An inline comment may carry a type annotation, ``# type: int``, where the
  type is one of ``str`` (the default), ``int``, ``bool``, ``url`` or
  ``secret``.  The word ``optional`` in the comment marks the key as not
  required, e.g. ``# type: int, optional``.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`.

Diagnostics
-----------
- ``missing``: a required documented key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a documented key's value does not fit its type.

Values are shown in diagnostics only through :func:`display_value`: any value
of a ``secret``-typed key, or of a key whose name looks sensitive (``TOKEN``,
``PASSWORD``, ``API_KEY`` ...), is replaced by :data:`MASK` so raw secrets never
appear in messages, ``repr`` output or :func:`format_diagnostics`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

MASK = "<masked>"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"(SECRET|TOKEN|PASSWORD|PASSWD|PWD|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIAL|AUTH|SESSION_?KEY|SIGNING_?KEY|DSN)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from a ``.env.example`` file."""

    key: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """A contract violation; ``value`` is already masked when sensitive."""

    code: str
    key: str
    message: str
    value: Optional[str] = None


def is_sensitive_name(key: str) -> bool:
    """Return True when ``key`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(key))


def display_value(key: str, value: str, spec: Optional[EnvSpec] = None) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when sensitive."""
    if is_sensitive_name(key) or (spec is not None and spec.sensitive):
        return MASK
    return repr(value)


def _split_value(raw: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into (value, inline comment)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        value, rest = raw[1:end], raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, rest[1:].strip()
    if raw.startswith("#"):
        return "", raw[1:].strip()
    match = re.search(r"\s#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :].strip()


def parse_env_example(text: str) -> Dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name."""
    specs: Dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, rest = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(rest, lineno)
        type_match = _TYPE_RE.search(comment)
        type_name = type_match.group(1).lower() if type_match else "str"
        if type_name not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unknown type {type_name!r} for {key}")
        specs[key] = EnvSpec(
            key=key,
            type=type_name,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
            default=value,
        )
    return specs


def value_matches_type(value: str, type_name: str) -> bool:
    """Return True when ``value`` is valid for ``type_name``."""
    if type_name == "int":
        return bool(_INT_RE.match(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvSpec], candidate: Mapping[str, str]
) -> List[EnvDiagnostic]:
    """Validate ``candidate`` against ``specs``; diagnostics sorted by key, code."""
    diagnostics: List[EnvDiagnostic] = []
    for key, spec in specs.items():
        if key not in candidate:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic("missing", key, f"{key}: required key is missing")
                )
            continue
        value = candidate[key]
        if not value_matches_type(value, spec.type):
            shown = display_value(key, value, spec)
            diagnostics.append(
                EnvDiagnostic(
                    "type_mismatch",
                    key,
                    f"{key}: expected {spec.type}, got {shown}",
                    shown,
                )
            )
    for key in candidate:
        if key not in specs:
            shown = display_value(key, candidate[key])
            diagnostics.append(
                EnvDiagnostic(
                    "extra",
                    key,
                    f"{key}: undocumented key (value {shown})",
                    shown,
                )
            )
    return sorted(diagnostics, key=lambda d: (d.key, d.code))


def check_env_file(text: str, candidate: Mapping[str, str]) -> List[EnvDiagnostic]:
    """Parse ``.env.example`` text and validate ``candidate`` against it."""
    return check_env_contract(parse_env_example(text), candidate)


def format_diagnostics(diagnostics: List[EnvDiagnostic]) -> str:
    """Render diagnostics one per line as ``[code] message``."""
    return "\n".join(f"[{d.code}] {d.message}" for d in diagnostics)
