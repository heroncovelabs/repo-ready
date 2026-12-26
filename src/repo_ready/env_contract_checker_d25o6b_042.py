"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`;
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it and returns an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=value`` with an optional leading ``export``.
- Values may be double-quoted (``\\n``, ``\\t``, ``\\"`` and ``\\\\`` escapes),
  single-quoted (literal) or unquoted.  An unquoted value ends at the first
  ``#`` that starts it or follows whitespace; a ``#`` inside quotes is part of the value.
- An inline comment may annotate the entry: ``# type: int``, ``bool``, ``url``
  or ``secret`` (any non-blank value) sets the expected type, and the word ``optional`` marks a key
  that may be absent.  Every other documented key is required.

Diagnostics
-----------
A report holds :class:`EnvDiagnostic` entries of kind ``missing_key``,
``extra_key`` or ``type_mismatch``, sorted by kind in :data:`KINDS` order and
then by key.  The value of a key annotated ``secret`` or with a sensitive name
(see :func:`is_sensitive_name`) is always replaced by :data:`MASK`, and URL
passwords are redacted, so raw secret values never reach diagnostic output.
Parse errors cite the line number only, never the line content.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPE_MISMATCH",
    "TYPES",
    "EnvContractReport",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds, in report order.
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported ``# type:`` annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")
#: Replacement shown for every masked value; constant so lengths never leak.
MASK = "******"

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}

#: Name fragments that mark a value as sensitive wherever they appear.
_SENSITIVE_SUBSTRINGS = ("SECRET", "PASSWORD", "PASSWD", "TOKEN", "CREDENTIAL", "PRIVATE")
#: Name parts (split on ``_``) that mark a value as sensitive.
_SENSITIVE_PARTS = frozenset({"KEY", "APIKEY", "PASS", "PWD", "AUTH", "DSN", "SALT", "COOKIE"})


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    key: str
    example: str
    type: str | None
    required: bool
    line: int

    @property
    def secret(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``value`` is already masked for display."""

    kind: str
    key: str
    message: str
    value: str | None = None


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`check_env_contract`."""

    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        """Return one ``kind: message`` line per diagnostic, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.diagnostics)


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` names a value that looks like a credential."""
    upper = key.upper()
    if any(fragment in upper for fragment in _SENSITIVE_SUBSTRINGS):
        return True
    return any(part in _SENSITIVE_PARTS for part in upper.split("_"))


def mask_value(value: str, *, secret: bool) -> str:
    """Return ``value`` safe for display: :data:`MASK` for secrets, URL passwords redacted."""
    if secret:
        return MASK
    try:
        parts = urlsplit(value)
        password = parts.password
    except ValueError:
        return value
    if not password:
        return value
    netloc = parts.netloc.replace(f":{password}@", f":{MASK}@", 1)
    return parts._replace(netloc=netloc).geturl()


def _parse_double_quoted(body: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, rest)`` for text following an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            following = body[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == '"':
            return "".join(chars), body[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated double-quoted value")


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, inline_comment)`` for the text after ``=``."""
    raw = raw.lstrip()
    if raw.startswith('"'):
        value, rest = _parse_double_quoted(raw[1:], lineno)
    elif raw.startswith("'"):
        close = raw.find("'", 1)
        if close < 0:
            raise ValueError(f"line {lineno}: unterminated single-quoted value")
        value, rest = raw[1:close], raw[close + 1 :]
    else:
        match = re.search(r"(^|\s)#", raw)
        if match is None:
            return raw.strip(), ""
        return raw[: match.start()].strip(), raw[match.end() :]
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise ValueError(f"line {lineno}: unexpected text after quoted value")
    return value, rest[1:]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name, in file order.

    Raises:
        ValueError: On a malformed line, an unknown ``# type:`` annotation or a
            duplicate key.  The message cites the line number, never its content.
    """
    specs: dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(raw_value, lineno)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else None
        if value_type is not None and value_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {value_type!r} for {key!r}")
        specs[key] = EnvVarSpec(
            key=key,
            example=value,
            type=value_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=lineno,
        )
    return specs


def _matches_type(value: str, value_type: str | None) -> bool:
    if value_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return bool(value.strip())
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> EnvContractReport:
    """Validate the candidate ``env`` mapping against parsed ``specs``.

    Reports required keys absent from ``env``, keys in ``env`` the contract
    does not document, and values that do not match their annotated type.

    Raises:
        TypeError: When a value in ``env`` is not a string.
    """
    diagnostics: list[EnvDiagnostic] = []
    for key, spec in specs.items():
        if key not in env:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING_KEY, key, f"required key {key!r} is not set")
                )
            continue
        value = env[key]
        if not isinstance(value, str):
            raise TypeError(f"value of {key!r} must be a string, got {type(value).__name__}")
        if not _matches_type(value, spec.type):
            shown = mask_value(value, secret=spec.secret)
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH,
                    key,
                    f"key {key!r} expects type {spec.type}, got {shown!r}",
                    shown,
                )
            )
    for key in env:
        if key in specs:
            continue
        value = env[key]
        if not isinstance(value, str):
            raise TypeError(f"value of {key!r} must be a string, got {type(value).__name__}")
        shown = mask_value(value, secret=is_sensitive_name(key))
        diagnostics.append(
            EnvDiagnostic(
                EXTRA_KEY,
                key,
                f"key {key!r} is not documented in .env.example (value {shown!r})",
                shown,
            )
        )
    diagnostics.sort(key=lambda item: (_KIND_ORDER[item.kind], item.key))
    return EnvContractReport(tuple(diagnostics))
