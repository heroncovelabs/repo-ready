"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a sorted list of :class:`EnvDiagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\n``, ``\\t``, ``\\"`` and ``\\\\`` escapes).
- An inline comment follows the value (for unquoted values it must be preceded
  by whitespace).  It may carry a type annotation, ``# type: int``, where the
  type is one of ``str``, ``int``, ``bool``, ``url`` or ``secret``, and the word
  ``optional`` to mark the key as not required: ``# type: int, optional``.
  Keys without an annotation are required strings.

Malformed lines, unknown types and duplicate keys raise
:class:`EnvExampleError`, whose message carries the line number and key but
never the value.

Diagnostics
-----------
``missing``
    a required key is absent from the candidate mapping;
``extra``
    the candidate defines a key the contract does not document;
``type_mismatch``
    a value does not parse as its declared type.

Values of ``secret``-typed keys and of keys with a sensitive name (containing
a token such as ``PASSWORD``, ``TOKEN``, ``SECRET`` or ``KEY``) are replaced by
:data:`MASK` everywhere in diagnostics; other values have any URL password
redacted.  Raw sensitive values are never stored on a diagnostic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

MASK = "****"

SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

# Whole name tokens (split on ``_`` and digits) that mark a key as sensitive.
SENSITIVE_NAME_TOKENS = frozenset(
    {"AUTH", "COOKIE", "KEY", "PASS", "PIN", "PRIVATE", "PWD", "SALT", "SESSION"}
)
# Substrings that mark a key as sensitive wherever they appear in the name.
SENSITIVE_NAME_FRAGMENTS = (
    "APIKEY",
    "CREDENTIAL",
    "PASSPHRASE",
    "PASSWD",
    "PASSWORD",
    "SECRET",
    "SIGNATURE",
    "TOKEN",
)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_NAME_TOKEN_RE = re.compile(r"[A-Z]+|[0-9]+")
_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_URL_PASSWORD_RE = re.compile(r"(://[^/?#@\s:]*:)[^/?#@\s]*@")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}
_KIND_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


class EnvExampleError(ValueError):
    """A ``.env.example`` line could not be parsed."""


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """A contract violation; ``value`` is already masked or redacted."""

    kind: str
    key: str
    message: str
    value: Optional[str] = None

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    upper = name.upper()
    if any(fragment in upper for fragment in SENSITIVE_NAME_FRAGMENTS):
        return True
    tokens = _NAME_TOKEN_RE.findall(upper)
    return any(token in SENSITIVE_NAME_TOKENS for token in tokens)


def mask_value(value: str, sensitive: bool) -> str:
    """Render ``value`` for diagnostics without leaking secrets."""
    if sensitive:
        return MASK
    return repr(_URL_PASSWORD_RE.sub(r"\1" + MASK + "@", value))


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            raise EnvExampleError(f"line {number}: expected KEY=value")
        value, comment = _split_value(rest.strip(), number, key)
        value_type, required = _parse_annotation(comment, number, key)
        if key in specs:
            raise EnvExampleError(f"line {number}: duplicate key {key}")
        specs[key] = EnvVarSpec(key, value, value_type, required, number)
    return specs


def load_env_example(path: "str | Path") -> Dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> List[EnvDiagnostic]:
    """Validate ``candidate`` against ``specs``; return sorted diagnostics."""
    diagnostics: List[EnvDiagnostic] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic("missing", name, "required key is not set")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value of {name} must be a string")
        if not _matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            diagnostics.append(
                EnvDiagnostic(
                    "type_mismatch",
                    name,
                    f"expected {spec.type}, got {shown}",
                    shown,
                )
            )
    for name in candidate:
        if name not in specs:
            shown = mask_value(str(candidate[name]), is_sensitive_name(name))
            diagnostics.append(
                EnvDiagnostic(
                    "extra", name, f"undocumented key (value {shown})", shown
                )
            )
    diagnostics.sort(key=lambda d: (d.key, _KIND_ORDER[d.kind]))
    return diagnostics


def format_report(diagnostics: List[EnvDiagnostic]) -> str:
    """Render diagnostics one per line; an empty list reports success."""
    if not diagnostics:
        return "env contract OK"
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)


def _split_value(rest: str, number: int, key: str) -> Tuple[str, str]:
    """Split the text after ``=`` into the value and the inline comment."""
    if rest[:1] in ("'", '"'):
        value, end = _read_quoted(rest, number, key)
        trailer = rest[end:].strip()
        if trailer and not trailer.startswith("#"):
            raise EnvExampleError(
                f"line {number}: unexpected text after quoted value of {key}"
            )
        return value, trailer[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _read_quoted(rest: str, number: int, key: str) -> Tuple[str, int]:
    """Read a quoted value at the start of ``rest``; return it and its end."""
    quote = rest[0]
    chars: List[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == quote:
            return "".join(chars), index + 1
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            index += 1
            chars.append(_ESCAPES.get(rest[index], "\\" + rest[index]))
        else:
            chars.append(char)
        index += 1
    raise EnvExampleError(f"line {number}: unterminated quote in value of {key}")


def _parse_annotation(comment: str, number: int, key: str) -> Tuple[str, bool]:
    """Extract the declared type and requiredness from an inline comment."""
    value_type = "str"
    match = _TYPE_RE.search(comment)
    if match is not None:
        value_type = match.group(1).lower()
        if value_type not in SUPPORTED_TYPES:
            raise EnvExampleError(
                f"line {number}: unknown type {match.group(1)!r} for {key}"
            )
    return value_type, _OPTIONAL_RE.search(comment) is None


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT_RE.match(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return value != ""
    return True
