"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same, sorted diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (supporting ``\\n``, ``\\t``, ``\\"`` and ``\\\\``).  A
  ``#`` inside quotes is part of the value; after an unquoted value it starts a
  comment only when preceded by whitespace.
- The trailing comment may carry an annotation ``type: int|bool|url|secret|str``
  (default ``str``) and the word ``optional``, e.g.
  ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url, optional``.
  Keys are required unless marked ``optional``.

Validation
----------
:func:`check_env_contract` reports ``missing`` (a required key is absent),
``extra`` (a candidate key the contract does not document) and
``type_mismatch`` (a value that does not parse as its declared type).  Empty
values of optional keys are accepted.

Masking
-------
Values of keys annotated ``secret`` or whose name looks sensitive (see
:data:`SENSITIVE_NAME_PARTS`) are replaced by :data:`MASK` in every diagnostic.
Values of undocumented keys are never reported, and parse errors only name the
line number, so raw values cannot leak through them either.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit

MASK = "********"
KNOWN_TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_NAME_PARTS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PWD",
    "TOKEN",
    "API_KEY",
    "APIKEY",
    "PRIVATE_KEY",
    "ACCESS_KEY",
    "CREDENTIAL",
    "AUTH",
    "SESSION",
    "COOKIE",
    "SALT",
    "DSN",
)

_KIND_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ENTRY_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}


class EnvExampleParseError(ValueError):
    """Raised for malformed ``.env.example`` content; never quotes line text."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key of the contract."""

    key: str
    type: str = "str"
    required: bool = True
    example: str = ""
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class Diagnostic:
    """A single contract violation; ``value`` is already masked if needed."""

    kind: str
    key: str
    message: str
    value: str | None = None

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


@dataclass(frozen=True)
class ContractReport:
    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(str(diagnostic) for diagnostic in self.diagnostics)


def is_sensitive_name(key: str) -> bool:
    upper = key.upper()
    return any(part in upper for part in SENSITIVE_NAME_PARTS)


def mask_value(spec: EnvSpec | None, key: str, value: str) -> str:
    """Return ``value`` for display, masked when the key is secret or sensitive."""
    if (spec is not None and spec.sensitive) or is_sensitive_name(key):
        return MASK
    return value


def _parse_double_quoted(text: str, lineno: int) -> tuple[str, str]:
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            following = text[index + 1]
            chars.append(_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == '"':
            return "".join(chars), text[index + 1 :]
        chars.append(char)
        index += 1
    raise EnvExampleParseError(f"line {lineno}: unterminated double-quoted value")


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    if raw.lstrip()[:1] in ('"', "'"):
        raw = raw.lstrip()
    if raw.startswith('"'):
        value, rest = _parse_double_quoted(raw, lineno)
    elif raw.startswith("'"):
        end = raw.find("'", 1)
        if end == -1:
            raise EnvExampleParseError(f"line {lineno}: unterminated single-quoted value")
        value, rest = raw[1:end], raw[end + 1 :]
    else:
        match = re.search(r"\s#", raw)
        if match is None:
            return raw.strip(), ""
        return raw[: match.start()].strip(), raw[match.start() :].strip()[1:]
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise EnvExampleParseError(f"line {lineno}: unexpected text after quoted value")
    return value, rest[1:]


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name."""
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ENTRY_RE.match(stripped)
        if match is None:
            raise EnvExampleParseError(f"line {lineno}: expected KEY=value")
        key, raw = match.groups()
        if key in specs:
            raise EnvExampleParseError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(raw, lineno)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in KNOWN_TYPES:
            raise EnvExampleParseError(f"line {lineno}: unknown type {value_type!r} for {key}")
        specs[key] = EnvSpec(
            key=key,
            type=value_type,
            required=_OPTIONAL_RE.search(comment) is None,
            example=value,
            line=lineno,
        )
    return specs


def _is_valid_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(parts.scheme) and bool(parts.netloc)


def value_matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT_RE.match(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if value_type == "url":
        return _is_valid_url(value.strip())
    if value_type == "secret":
        return value != ""
    return True


def check_env_contract(
    contract: Mapping[str, EnvSpec] | str, candidate: Mapping[str, str]
) -> ContractReport:
    """Validate ``candidate`` against ``contract`` (specs or ``.env.example`` text)."""
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    diagnostics: list[Diagnostic] = []
    for key, spec in specs.items():
        if key not in candidate:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", key, f"required key is not set (expected {spec.type})")
                )
            continue
        value = candidate[key]
        if value == "" and not spec.required:
            continue
        if not value_matches_type(value, spec.type):
            shown = mask_value(spec, key, value)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    key,
                    f"expected {spec.type}, got {shown!r}",
                    value=shown,
                )
            )
    for key in candidate:
        if key not in specs:
            diagnostics.append(
                Diagnostic("extra", key, "key is not documented in .env.example")
            )
    diagnostics.sort(key=lambda d: (_KIND_ORDER[d.kind], d.key))
    return ContractReport(tuple(diagnostics))
