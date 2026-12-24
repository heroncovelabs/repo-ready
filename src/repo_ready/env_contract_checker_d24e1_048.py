"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: :func:`parse_env_example` turns the
text of a ``.env.example`` file into a mapping of :class:`EnvVarSpec`, and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a sorted list of :class:`EnvDiagnostic`:

- ``missing_key``: a required key that the candidate does not define;
- ``extra_key``: a candidate key that the example does not document;
- ``type_mismatch``: a value that does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare
(an inline comment starts at whitespace followed by ``#``) or wrapped in single
or double quotes, in which case ``#`` inside the quotes is part of the value.
An inline comment may carry annotations:

- ``type: int|bool|url|secret`` sets the expected type (default: untyped);
- the word ``optional`` marks the key as not required (default: required).

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number, never the value.

Masking
-------
Values of keys annotated ``type: secret`` or whose name contains a sensitive
word (``SECRET``, ``PASSWORD``, ``TOKEN``, ``KEY``, ...) are replaced by
:data:`MASK` in every diagnostic message.  Extra keys are reported by name
only, so undocumented values never appear either.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional
from urllib.parse import urlsplit

MASK = "******"
SUPPORTED_TYPES = ("int", "bool", "url", "secret")
SENSITIVE_WORDS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "TOKEN",
    }
)

_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT_RE = re.compile(r"[+-]?\d+")
_ASSIGN_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str
    type: Optional[str] = None
    required: bool = True

    @property
    def secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` never holds a raw sensitive value."""

    kind: str
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` contains a sensitive word between underscores."""
    return any(word in SENSITIVE_WORDS for word in name.upper().split("_"))


def mask_value(key: str, value: str, spec: Optional[EnvVarSpec] = None) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` if it is sensitive."""
    if (spec is not None and spec.secret) or is_sensitive_name(key):
        return MASK
    return repr(value)


def _split_value(raw: str, lineno: int) -> "tuple[str, str]":
    """Split the text after ``=`` into its value and inline comment."""
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        value, rest = raw[1:end], raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, rest[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGN_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        name, raw = match.groups()
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(raw, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else None
        if var_type is not None and var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {name}")
        specs[name] = EnvVarSpec(
            name=name,
            default=value,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
        )
    return specs


def _matches_type(value: str, var_type: Optional[str]) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> List[EnvDiagnostic]:
    """Compare ``candidate`` with ``specs`` and return sorted diagnostics."""
    diagnostics: List[EnvDiagnostic] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic("missing_key", name, f"{name}: required key is missing")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"{name}: value must be a string")
        if not _matches_type(value, spec.type):
            shown = mask_value(name, value, spec)
            diagnostics.append(
                EnvDiagnostic(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown}",
                )
            )
    for name in candidate:
        if name not in specs:
            diagnostics.append(
                EnvDiagnostic("extra_key", name, f"{name}: key is not documented")
            )
    return sorted(diagnostics, key=lambda d: (d.kind, d.key))


def format_diagnostics(diagnostics: List[EnvDiagnostic]) -> str:
    """Render diagnostics one per line as ``kind: message``."""
    return "\n".join(f"{d.kind}: {d.message}" for d in diagnostics)
