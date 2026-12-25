"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping (typically
``os.environ``) against them, returning sorted :class:`EnvFinding` objects.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.
- Values may be unquoted, ``'single quoted'`` (literal) or ``"double quoted"``
  (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes are decoded).
- An inline comment follows the value after whitespace and ``#``.  It may
  carry ``type: int|bool|url|secret`` and the word ``optional``, e.g.
  ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url, optional``.
  Untyped keys accept any string; keys are required unless marked optional.

Findings and masking
--------------------
Findings have ``kind`` (one of :data:`KINDS`), ``key`` and ``message``.  A key
annotated ``type: secret`` or whose name looks sensitive (see
:func:`is_sensitive_name`) never has its value reported: messages show
:data:`MASK` instead.  Parse errors cite only the line number, never content.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported ``# type:`` annotations; ``str`` is the implicit default.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every masked value.
MASK = "****"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_URL_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
#: Name parts (split on ``_``) that mark a key as sensitive.
_SENSITIVE_PARTS = frozenset(
    {
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "APIKEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "SESSION",
        "TOKEN",
    }
)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file.

    ``example`` is the documented value; it is excluded from ``repr`` so a
    placeholder secret never leaks through debugging output.
    """

    key: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def masked(self) -> bool:
        """Whether values for this key must never appear in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation reported by :func:`check_env_contract`."""

    kind: str
    key: str
    message: str


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` names a credential-like value (``DB_PASSWORD``, ``API_KEY`` ...)."""
    return any(part in _SENSITIVE_PARTS for part in key.upper().split("_"))


def _parse_double_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, remainder)`` for ``rest`` that starts with ``"``."""
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == "\\" and index + 1 < len(rest):
            escaped = rest[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(escaped, "\\" + escaped))
            index += 2
            continue
        if char == '"':
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    rest = rest.strip()
    if rest.startswith('"'):
        value, remainder = _parse_double_quoted(rest, line_no)
    elif rest.startswith("'"):
        close = rest.find("'", 1)
        if close < 0:
            raise ValueError(f"line {line_no}: unterminated single-quoted value")
        value, remainder = rest[1:close], rest[close + 1 :]
    else:
        if rest.startswith("#"):
            return "", rest[1:].strip()
        match = re.search(r"\s#", rest)
        if match is None:
            return rest, ""
        return rest[: match.start()].rstrip(), rest[match.end() :].strip()
    remainder = remainder.strip()
    if remainder and not remainder.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value")
    return value, remainder[1:].strip()


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name, in file order.

    Raises:
        ValueError: On a malformed line, an invalid or duplicate key, an
            unterminated quote or an unknown ``type:`` annotation.  Messages
            cite the line number only, never the line content.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {line_no}: expected KEY=value")
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: invalid key name")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(rest, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        type_name = type_match.group(1).lower() if type_match else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {type_name!r} for {key!r}")
        specs[key] = EnvVarSpec(
            key=key,
            type=type_name,
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
            example=value,
        )
    return specs


def _matches_type(type_name: str, value: str) -> bool:
    if type_name == "int":
        return _INT.fullmatch(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOL_WORDS
    if type_name == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(_URL_SCHEME.fullmatch(parts.scheme) and parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def _shown(value: str, masked: bool) -> str:
    return MASK if masked else repr(value)


def check_env_contract(
    example: str | Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> list[EnvFinding]:
    """Validate ``candidate`` against a ``.env.example`` contract.

    Args:
        example: ``.env.example`` text or the result of :func:`parse_env_example`.
        candidate: The runtime mapping to check, e.g. ``os.environ``.

    Returns:
        Findings sorted by kind in :data:`KINDS` order, then key: required keys
        absent from ``candidate``, candidate keys the contract does not
        document, and documented keys whose value does not match their type.
        Secret-annotated and sensitive-named values are shown as :data:`MASK`.
    """
    specs = parse_env_example(example) if isinstance(example, str) else example
    findings: list[EnvFinding] = []
    for key, spec in specs.items():
        if key not in candidate:
            if spec.required:
                findings.append(
                    EnvFinding(MISSING_KEY, key, f"required key {key!r} is missing")
                )
            continue
        value = candidate[key]
        if not _matches_type(spec.type, value):
            findings.append(
                EnvFinding(
                    TYPE_MISMATCH,
                    key,
                    f"key {key!r} expects type {spec.type}, "
                    f"got {_shown(value, spec.masked)}",
                )
            )
    for key in candidate:
        if key not in specs:
            shown = _shown(candidate[key], is_sensitive_name(key))
            findings.append(
                EnvFinding(EXTRA_KEY, key, f"key {key!r} is not documented (value {shown})")
            )
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings as ``kind: message`` lines (values already masked)."""
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
