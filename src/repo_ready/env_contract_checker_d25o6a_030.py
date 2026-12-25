"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a sorted list of :class:`Diagnostic`:

- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key the example does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
Blank lines and lines starting with ``#`` are ignored.  Every other line is
``KEY=value``, optionally prefixed with ``export``.  Values may be single or
double quoted (a ``#`` inside quotes is part of the value); an unquoted value
ends at the first ``#`` preceded by whitespace.  The trailing comment may carry
annotations:

- ``# type: int|bool|url|secret`` sets the value type (default ``str``);
- the word ``optional`` marks the key as not required (default required).

For example ``DB_PASSWORD="" # type: secret`` or ``PORT=8000 # type: int optional``.
Malformed lines and unknown types raise :class:`ValueError` naming the line.

Masking
-------
Values of keys annotated ``secret`` or whose name looks sensitive (contains a
token such as ``PASSWORD``, ``TOKEN``, ``SECRET`` or ``KEY``) are replaced with
:data:`MASK` in every diagnostic, so raw secret values never appear in output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Tuple
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "VALID_TYPES",
    "Diagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "********"
VALID_TYPES = ("str", "int", "bool", "url", "secret")

_SENSITIVE_TOKENS = frozenset(
    {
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
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"^(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*(?P<type>[A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never contains a raw secret."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a secret (e.g. ``API_KEY``)."""
    tokens = re.split(r"[^A-Za-z0-9]+", name.upper())
    return any(token in _SENSITIVE_TOKENS for token in tokens)


def _split_value(rest: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated {quote} quoted value")
        value, tail = rest[1:end], rest[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, tail[1:].strip()
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].strip(), rest[match.end() :].strip()


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=value")
        key = match.group("key")
        if not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: invalid key {key!r}")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(match.group("rest"), lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group("type").lower() if type_match else "str"
        if var_type not in VALID_TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=lineno,
            example=value,
        )
    return specs


def _type_error(var_type: str, value: str) -> str:
    """Return why ``value`` is not a valid ``var_type``, or ``""`` if it is."""
    if var_type == "int" and not _INT_RE.fullmatch(value.strip()):
        return "expected int"
    if var_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected bool (true/false/1/0/yes/no/on/off)"
    if var_type == "url":
        parts = urlsplit(value.strip())
        if not (parts.scheme and parts.netloc):
            return "expected url with scheme and host"
    if var_type == "secret" and not value:
        return "expected non-empty secret"
    return ""


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> List[Diagnostic]:
    """Validate ``env`` against ``specs``; diagnostics are sorted by key, kind."""
    diagnostics: List[Diagnostic] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", name, f"required {spec.type} key is not set")
                )
            continue
        value = env[name]
        reason = _type_error(spec.type, value)
        if reason:
            sensitive = spec.type == "secret" or is_sensitive_name(name)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    name,
                    f"{reason}, got {_display(value, sensitive)}",
                )
            )
    for name in env:
        if name not in specs:
            shown = _display(env[name], is_sensitive_name(name))
            diagnostics.append(
                Diagnostic("extra", name, f"undocumented key with value {shown}")
            )
    return sorted(diagnostics, key=lambda d: (d.key, d.kind))


def format_diagnostics(diagnostics: List[Diagnostic]) -> str:
    """Render diagnostics one per line (values are already masked)."""
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
