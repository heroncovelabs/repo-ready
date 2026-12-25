"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract text; :func:`check_env_contract` validates a candidate mapping
(typically ``os.environ``) and returns sorted :class:`EnvDiagnostic` objects.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=value``, optionally prefixed with ``export``.
- Values may be double-quoted (``\\"`` and ``\\\\`` escapes), single-quoted
  (literal) or bare.  A bare value ends at the first ``#`` preceded by
  whitespace, which starts an inline comment.
- An inline comment may carry ``type: int|bool|url|secret|str`` (default
  ``str``) and the word ``optional``; every other key is required.  A
  ``secret`` value must be non-blank; ``str`` accepts anything.  Example::

      PORT=8080            # type: int
      DEBUG="false"        # type: bool, optional
      API_TOKEN=changeme   # type: secret

Malformed lines and unknown types raise :class:`ValueError` naming the line
number only, never the value.

Diagnostics
-----------
``missing`` (a required key is absent), ``extra`` (a key the contract does not
document) and ``type_mismatch`` (a value does not parse as its declared type).
Diagnostics are sorted by kind in :data:`KINDS` order, then key.  Values of
``secret``-typed keys and of keys with sensitive names (see
:func:`is_sensitive_name`) are always rendered as :data:`MASK`; other values
have any password embedded in a URL masked.  Diagnostics never store raw
values, so their ``repr`` is safe to log as well.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPE_MISMATCH",
    "TYPES",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "parse_env_example",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
MASK = "****"

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_PASSWORD_RE = re.compile(r"(://[^/\s:@]*:)[^@/\s]*@")

#: Name parts (split on ``_``) that mark a key as sensitive.
_SENSITIVE_PARTS = frozenset({"KEY", "PWD", "AUTH", "SALT", "DSN", "PASS", "PRIVATE"})
#: Substrings that mark a key as sensitive wherever they appear.
_SENSITIVE_SUBSTRINGS = ("SECRET", "PASSWORD", "PASSWD", "TOKEN", "CREDENTIAL", "APIKEY")


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key: its example default, declared type and flags."""

    name: str
    default: str
    type: str = "str"
    required: bool = True

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` holds masked values only."""

    kind: str
    key: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``DB_PASSWORD``, ``API_KEY``)."""
    upper = name.upper()
    if any(marker in upper for marker in _SENSITIVE_SUBSTRINGS):
        return True
    return any(part in _SENSITIVE_PARTS for part in upper.split("_"))


def _parse_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, trailing_text)`` for a value starting with a quote."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            chars.append(rest[index + 1])
            index += 2
            continue
        if char == quote:
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated quoted value")


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        value, trailing = _parse_quoted(rest, line_no)
        trailing = trailing.strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, trailing[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a line that is not ``KEY=value``, a duplicate key, an
            unterminated quote or an unknown ``type:`` annotation.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(rest, line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {key!r}")
        specs[key] = EnvVarSpec(
            name=key,
            default=value,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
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
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return bool(value.strip())
    return True


def _display(value: str, sensitive: bool) -> str:
    """Render ``value`` for a diagnostic, masking anything secret."""
    if sensitive:
        return MASK
    return repr(_URL_PASSWORD_RE.sub(rf"\1{MASK}@", value))


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Validate ``env`` against ``contract`` (``.env.example`` text or parsed specs).

    Returns:
        :class:`EnvDiagnostic` objects sorted by kind, then key; empty when
        ``env`` satisfies the contract.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    diagnostics: list[EnvDiagnostic] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING, name, f"{name}: required {spec.type} key is missing")
                )
            continue
        value = env[name]
        if not _matches_type(value, spec.type):
            shown = _display(value, spec.sensitive)
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH, name, f"{name}: expected {spec.type}, got {shown}"
                )
            )
    for name in env:
        if name not in specs:
            shown = _display(env[name], is_sensitive_name(name))
            diagnostics.append(
                EnvDiagnostic(
                    EXTRA, name, f"{name}: undocumented key (value {shown}) is not in .env.example"
                )
            )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line as ``kind: message``."""
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
