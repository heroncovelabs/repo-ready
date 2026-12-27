"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract and :func:`check_env_contract` compares a candidate mapping (for
example ``os.environ``) with it, returning an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=value``, optionally prefixed with ``export``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\`` and ``\\n`` escapes are decoded).
- An inline comment follows the value after whitespace (or directly after a
  closing quote): ``PORT=8080  # listening port``.
- An inline comment may carry a type annotation, ``# type: <type>``, where
  ``<type>`` is one of :data:`TYPES`.  A trailing ``?`` (``# type: int?``)
  marks the key optional; keys are required otherwise.  Keys without an
  annotation have type ``str`` and accept any value.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number.

Findings and masking
--------------------
A finding is ``missing`` (a required key is absent), ``extra`` (the candidate
holds a key the contract does not document) or ``type_mismatch`` (a value does
not match the annotated type).  Findings are sorted by kind in :data:`KINDS`
order, then key.  Diagnostics never contain a raw value of a ``secret``-typed
key or of a key whose name looks sensitive (see :func:`is_sensitive_name`):
such values are rendered as :data:`MASK`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractReport",
    "EnvEntry",
    "EnvFinding",
    "check_env_contract",
    "is_sensitive_name",
    "load_env_example",
    "parse_env_example",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Finding kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types; ``str`` is the default for unannotated keys.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
#: Placeholder shown instead of a sensitive value.  Its length is fixed so the
#: mask does not leak the length of the value.
MASK = "******"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype:\s*([A-Za-z]+)(\?)?")
_INT = re.compile(r"[+-]?[0-9]+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}
#: Name parts (split on ``_``) that mark a key as sensitive.
_SENSITIVE_PARTS = frozenset(
    {
        "AUTH",
        "APIKEY",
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


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file.

    ``default`` is the example value; it is left out of ``repr`` so a secret
    placeholder never ends up in logs.
    """

    key: str
    type: str
    required: bool
    line: int
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvFinding:
    """One diagnostic; ``value`` is already masked when the key is sensitive."""

    kind: str
    key: str
    message: str
    value: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EnvContractReport:
    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        if self.ok:
            return "env contract satisfied"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "findings": [finding.to_dict() for finding in self.findings]}


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` names a value that must be masked (``API_KEY``, ``DB_PASSWORD`` ...)."""
    return any(part in _SENSITIVE_PARTS for part in key.upper().split("_"))


def _parse_double_quoted(body: str, line_number: int) -> tuple[str, str]:
    """Decode a double-quoted value; return ``(value, rest_after_closing_quote)``."""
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
    raise ValueError(f"line {line_number}: unterminated double-quoted value")


def _split_value(raw: str, line_number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    raw = raw.strip()
    if raw.startswith('"'):
        value, rest = _parse_double_quoted(raw[1:], line_number)
    elif raw.startswith("'"):
        close = raw.find("'", 1)
        if close < 0:
            raise ValueError(f"line {line_number}: unterminated single-quoted value")
        value, rest = raw[1:close], raw[close + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", raw)
        if match is None:
            return raw, ""
        return raw[: match.start()].rstrip(), raw[match.end() :]
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise ValueError(f"line {line_number}: unexpected text after quoted value")
    return value, rest[1:]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order."""
    entries: dict[str, EnvEntry] = {}
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {line_number}: expected KEY=value")
        if key in entries:
            raise ValueError(f"line {line_number}: duplicate key {key!r}")
        value, comment = _split_value(raw_value, line_number)
        value_type, required = "str", True
        annotation = _TYPE_ANNOTATION.search(comment)
        if annotation is not None:
            value_type = annotation.group(1).lower()
            if value_type not in TYPES:
                raise ValueError(f"line {line_number}: unknown type {annotation.group(1)!r}")
            required = annotation.group(2) is None
        entries[key] = EnvEntry(key, value_type, required, line_number, value)
    return entries


def load_env_example(path: str | Path) -> dict[str, EnvEntry]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOL_WORDS
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return bool(value)
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    contract: Mapping[str, EnvEntry], candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` against the parsed ``contract``.

    Reports required keys absent from ``candidate``, keys of ``candidate``
    the contract does not document, and values that do not match their
    annotated type.  Sensitive values are masked in every finding.
    """
    findings: list[EnvFinding] = []
    for key, entry in contract.items():
        if key not in candidate:
            if entry.required:
                findings.append(EnvFinding(MISSING, key, f"required key {key!r} is not set"))
            continue
        value = candidate[key]
        if not _matches_type(value, entry.type):
            shown = _display(value, entry.sensitive)
            findings.append(
                EnvFinding(
                    TYPE_MISMATCH,
                    key,
                    f"key {key!r} expects type {entry.type}, got {shown}",
                    shown,
                )
            )
    for key in candidate:
        if key not in contract:
            shown = _display(candidate[key], is_sensitive_name(key))
            findings.append(
                EnvFinding(EXTRA, key, f"key {key!r} is not documented in .env.example", shown)
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return EnvContractReport(tuple(findings))
