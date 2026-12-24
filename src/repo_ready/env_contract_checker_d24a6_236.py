"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning sorted :class:`EnvDiagnostic` results.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- ``KEY=value`` or ``export KEY=value``; whitespace around ``=`` is allowed.
- Values may be single- or double-quoted.  A ``#`` inside quotes is part of
  the value; double-quoted values understand ``\\"``, ``\\\\`` and ``\\n``.
- An unquoted value ends at the first ``#`` preceded by whitespace (or at a
  ``#`` right after ``=``); the rest of the line is an inline comment.
- An inline comment may carry ``type: int``, ``type: bool``, ``type: url``,
  ``type: secret`` or ``type: str`` (the default), and the word ``optional``
  to mark a key that need not be present at runtime.  Every other key is
  required.

Diagnostics
-----------
Each diagnostic is one of :data:`KINDS`: a required key the candidate lacks
(``missing_key``), a candidate key the contract does not document
(``extra_key``) or a value that does not match its declared type
(``type_mismatch``).  The value shown in a diagnostic is masked as
:data:`MASK` when the key is annotated ``secret`` or its name looks sensitive
(``PASSWORD``, ``TOKEN``, ``API_KEY``, ...), and credentials embedded in URLs
are always redacted, so raw secret values never appear in any output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "load_env_example",
    "mask_value",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported type annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every masked value.
MASK = "******"

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSW(?:OR)?D|PWD|TOKEN|CREDENTIAL|PRIVATE|APIKEY|(?:^|_)(?:KEY|AUTH|SALT)(?:$|_)"
)
_URL_USERINFO = re.compile(r"(://)[^/@\s]+@")
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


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
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One result of :func:`check_env_contract`.

    ``value`` is the candidate value as safe to display (masked when
    sensitive), or ``None`` for a missing key.
    """

    kind: str
    key: str
    message: str
    value: str | None = None


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_NAME.search(name.upper()))


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` safe for display: :data:`MASK` if sensitive, URL credentials redacted."""
    if sensitive:
        return MASK
    return _URL_USERINFO.sub(rf"\1{MASK}@", value)


def _parse_quoted(rest: str, lineno: int) -> tuple[str, str]:
    """Split a quoted value from ``rest``; return ``(value, trailing comment)``."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            escaped = rest[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(escaped, "\\" + escaped))
            index += 2
            continue
        if char == quote:
            trailing = rest[index + 1 :].strip()
            if trailing and not trailing.startswith("#"):
                raise ValueError(f"line {lineno}: unexpected text after closing quote")
            return "".join(chars), trailing[1:]
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _parse_unquoted(rest: str) -> tuple[str, str]:
    """Split an unquoted value from its inline comment."""
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an unterminated quote, an unknown
            type annotation or a duplicate key.  Messages carry the line
            number but never the value.
    """
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT.match(line)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=value")
        name, rest = match.group(1), match.group(2)
        if rest[:1] in ("'", '"'):
            default, comment = _parse_quoted(rest, lineno)
        else:
            default, comment = _parse_unquoted(rest)
        annotation = _TYPE_ANNOTATION.search(comment)
        type_name = annotation.group(1).lower() if annotation else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {type_name!r} for {name}")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        specs[name] = EnvVarSpec(
            name=name,
            default=default,
            type=type_name,
            required=not _OPTIONAL.search(comment),
            line=lineno,
        )
    return specs


def load_env_example(path: str | Path) -> dict[str, EnvVarSpec]:
    """Read and parse the ``.env.example`` file at ``path``."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return bool(_INT.fullmatch(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOLS
    if type_name == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return bool(value)
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Compare ``candidate`` with ``specs`` from :func:`parse_env_example`.

    Returns:
        Diagnostics sorted by kind (in :data:`KINDS` order) then key; an empty
        list means the candidate satisfies the contract.

    Raises:
        TypeError: When a candidate key or value is not a string.
    """
    diagnostics: list[EnvDiagnostic] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
        spec = specs.get(key)
        if spec is None:
            shown = mask_value(value, is_sensitive_name(key))
            diagnostics.append(
                EnvDiagnostic(EXTRA_KEY, key, f"{key}: not documented in .env.example", shown)
            )
        elif not _matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH,
                    key,
                    f"{key}: expected {spec.type}, got {shown!r}",
                    shown,
                )
            )
    for name, spec in specs.items():
        if spec.required and name not in candidate:
            diagnostics.append(EnvDiagnostic(MISSING_KEY, name, f"{name}: required key is missing"))
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line as ``kind: message``."""
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
