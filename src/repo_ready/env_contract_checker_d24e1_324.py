"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``dict(os.environ)``) against them, returning an :class:`EnvContractReport`
whose diagnostics are sorted by kind and key.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=VALUE`` with an optional leading ``export``.
- Values may be unquoted, ``"double quoted"`` (supporting ``\\"``, ``\\\\``
  and ``\\n`` escapes) or ``'single quoted'`` (taken literally).  A ``#``
  inside quotes is part of the value; an unquoted value ends at a ``#`` that
  starts the value or follows whitespace.
- A trailing comment may carry a type annotation, ``# type: int``, with one of
  ``str`` (the default), ``int``, ``bool``, ``url`` or ``secret``, and the word
  ``optional`` to mark the key as not required: ``# type: url, optional``.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number.

Validation
----------
Diagnostics have one of three kinds:

- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key the example does not document;
- ``type``: a value does not match its annotated type.  An empty value for an
  optional key counts as unset and is not type-checked.

Masking
-------
Values of keys annotated ``secret`` or with a sensitive name (a ``_``-separated
part such as ``PASSWORD``, ``TOKEN``, ``KEY`` or ``SECRET``) are replaced by
:data:`MASK` in every diagnostic.  ``extra`` and ``missing`` diagnostics never
include values at all, and example defaults are kept out of ``repr``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvVarSpec",
    "EnvDiagnostic",
    "EnvContractReport",
    "parse_env_example",
    "is_sensitive_name",
    "check_env_contract",
]

MASK = "***"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+\Z")
_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = frozenset(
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
_KIND_ORDER = {"missing": 0, "extra": 1, "type": 2}
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)
    line: int = 0

    @property
    def is_secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """A single contract violation; ``message`` never holds a secret value."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


@dataclass(frozen=True)
class EnvContractReport:
    diagnostics: Tuple[EnvDiagnostic, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(str(diagnostic) for diagnostic in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return any(part in _SENSITIVE_PARTS for part in name.upper().split("_"))


def _parse_quoted(text: str, lineno: int) -> Tuple[str, str]:
    """Split a quoted value from ``text``; return ``(value, rest_of_line)``."""
    quote = text[0]
    chars: List[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == quote:
            return "".join(chars), text[index + 1 :]
        if quote == '"' and char == "\\" and index + 1 < len(text):
            following = text[index + 1]
            chars.append(_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _split_value(text: str, lineno: int) -> Tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    text = text.strip()
    if text[:1] in ("'", '"'):
        value, rest = _parse_quoted(text, lineno)
        rest = rest.strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, rest[1:]
    if text.startswith("#"):
        return "", text[1:]
    match = re.search(r"\s#", text)
    if match is None:
        return text, ""
    return text[: match.start()].rstrip(), text[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        default, comment = _split_value(rest, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            default=default,
            line=lineno,
        )
    return specs


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.match(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(_SCHEME_RE.match(parts.scheme) and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` against ``specs`` from :func:`parse_env_example`."""
    diagnostics: List[EnvDiagnostic] = []
    for name, spec in specs.items():
        value: Optional[str] = candidate.get(name)
        if value is None:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic("missing", name, f"{name} is required but not set")
                )
            continue
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be str, not {type(value).__name__}")
        if value == "" and not spec.required:
            continue
        if not _matches_type(value, spec.type):
            shown = MASK if spec.is_secret else repr(value)
            diagnostics.append(
                EnvDiagnostic("type", name, f"{name} expected {spec.type}, got {shown}")
            )
    for name in candidate:
        if name not in specs:
            diagnostics.append(
                EnvDiagnostic("extra", name, f"{name} is not documented in .env.example")
            )
    diagnostics.sort(key=lambda d: (_KIND_ORDER[d.kind], d.key))
    return EnvContractReport(tuple(diagnostics))
