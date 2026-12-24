"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: nothing is read from ``os.environ``
unless the caller passes it in.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=VALUE``, optionally prefixed with ``export``.
  ``KEY`` must match ``[A-Za-z_][A-Za-z0-9_]*``.
- ``VALUE`` may be unquoted, ``"double quoted"`` (``\\"`` and ``\\\\`` escapes)
  or ``'single quoted'`` (taken literally).  An unquoted value ends at the
  first ``#`` that starts the value or follows whitespace.
- A trailing comment may annotate the key: ``# type: int``, ``# type: bool``,
  ``# type: url`` or ``# type: secret`` (default ``str``).  The word
  ``optional`` anywhere in the comment marks the key optional; every other
  documented key is required.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
with the 1-based line number; the message never contains the value.

Findings
--------
:func:`check_env_contract` reports ``missing`` (a required key is absent),
``extra`` (a key the example does not document) and ``type_mismatch`` (a
value that does not parse as its declared type), sorted by kind in
:data:`KINDS` order and then key.  Values of ``secret``-typed keys and of keys
with a sensitive name (see :func:`is_sensitive_name`) are replaced by
:data:`MASK` everywhere a finding shows them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractReport",
    "EnvFinding",
    "EnvSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported annotation types.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for sensitive values; fixed length so it leaks nothing.
MASK = "****"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_TOKENS = frozenset(
    {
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
        "SALT",
        "SECRET",
        "TOKEN",
    }
)
_SENSITIVE_SUBSTRINGS = ("APIKEY", "PASSWORD", "SECRET", "TOKEN")


@dataclass(frozen=True)
class EnvSpec:
    """One key documented in ``.env.example``.

    ``default`` is excluded from ``repr`` so example placeholders for secrets
    never end up in logs.
    """

    key: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)
    line: int = 0


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``value`` is already masked when sensitive."""

    kind: str
    key: str
    message: str
    value: str | None = None


@dataclass(frozen=True)
class EnvContractReport:
    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        """Return one ``kind: message`` line per finding, or ``ok``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` looks like it holds a credential (``DB_PASSWORD``, ``API_KEY``...)."""
    upper = key.upper()
    if any(token in _SENSITIVE_TOKENS for token in upper.split("_")):
        return True
    return any(part in upper for part in _SENSITIVE_SUBSTRINGS)


def _split_quoted(rest: str, line_number: int) -> tuple[str, str]:
    """Return ``(value, remainder)`` for a value that starts with a quote."""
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
    raise ValueError(f"line {line_number}: unterminated {quote} quoted value")


def _split_unquoted(rest: str) -> tuple[str, str]:
    """Return ``(value, comment)`` for an unquoted value."""
    if rest.startswith("#"):
        return "", rest
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.start() :].strip()


def _parse_annotation(comment: str, line_number: int) -> tuple[str, bool]:
    """Return ``(type, required)`` from a trailing comment."""
    value_type = "str"
    match = _TYPE_ANNOTATION.search(comment)
    if match is not None:
        value_type = match.group(1).lower()
        if value_type not in TYPES:
            raise ValueError(
                f"line {line_number}: unknown type {match.group(1)!r}, expected one of {', '.join(TYPES)}"
            )
    return value_type, _OPTIONAL.search(comment) is None


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a line that is not ``KEY=VALUE``, an invalid key, an
            unterminated quote, text after a closing quote that is not a
            comment, an unknown type annotation or a duplicate key.
    """
    specs: dict[str, EnvSpec] = {}
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {line_number}: expected KEY=VALUE")
        rest = rest.strip()
        if rest[:1] in ("'", '"'):
            value, remainder = _split_quoted(rest, line_number)
            comment = remainder.strip()
            if comment and not comment.startswith("#"):
                raise ValueError(f"line {line_number}: unexpected text after quoted value")
        else:
            value, comment = _split_unquoted(rest)
        if key in specs:
            raise ValueError(f"line {line_number}: duplicate key {key!r}")
        value_type, required = _parse_annotation(comment, line_number)
        specs[key] = EnvSpec(key, value_type, required, value, line_number)
    return specs


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLEANS
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return bool(value)
    return True


def _display(key: str, value: str, spec: EnvSpec | None) -> str:
    """Return ``value`` as shown in a finding, masked when sensitive."""
    if (spec is not None and spec.type == "secret") or is_sensitive_name(key):
        return MASK
    return repr(value)


def check_env_contract(
    specs: Mapping[str, EnvSpec], env: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``env`` against ``specs`` from :func:`parse_env_example`.

    Raises:
        TypeError: When a key or value in ``env`` is not a string.
    """
    findings: list[EnvFinding] = []
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("env keys and values must be strings")
        spec = specs.get(key)
        shown = _display(key, value, spec)
        if spec is None:
            findings.append(
                EnvFinding(EXTRA, key, f"{key} is not documented in .env.example (value {shown})", shown)
            )
        elif not _matches_type(value, spec.type):
            findings.append(
                EnvFinding(
                    TYPE_MISMATCH,
                    key,
                    f"{key} expected {spec.type}, got {shown}",
                    shown,
                )
            )
    for key, spec in specs.items():
        if spec.required and key not in env:
            findings.append(EnvFinding(MISSING, key, f"{key} is required but not set"))
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return EnvContractReport(tuple(findings))
