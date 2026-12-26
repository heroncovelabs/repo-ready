"""Check a runtime environment mapping against a ``.env.example`` contract.

:func:`parse_env_example` reads ``.env.example`` text into an ordered mapping
of :class:`EnvEntry`.  Supported syntax:

- blank lines and full-line ``#`` comments are ignored;
- ``KEY=value`` and ``export KEY=value``;
- double-quoted values (with ``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes) and
  single-quoted literal values, which may contain ``#``;
- an unquoted value ends at a ``#`` preceded by whitespace, which starts an
  inline comment;
- the inline comment may carry ``type: int|bool|url|secret`` (otherwise the
  key is a plain ``str``) and the word ``optional``; every other key is
  required.

:func:`check_env_contract` validates a candidate mapping and returns findings
sorted by kind (:data:`KINDS` order) then key, so the result never depends on
mapping order.  Diagnostics mask the value of every key annotated
``type: secret`` or whose name looks sensitive (see :func:`is_sensitive_name`),
so raw secret values never appear in messages.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractFinding",
    "EnvEntry",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Finding kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
#: Fixed-width placeholder, so a mask never leaks the value's length.
MASK = "********"

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH|SIGNING|SALT",
    re.IGNORECASE,
)
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvEntry:
    """One key documented in ``.env.example``."""

    key: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; ``message`` never holds a raw sensitive value."""

    kind: str
    key: str
    message: str


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` looks like it names a credential (``DB_PASSWORD``, ``API_TOKEN``...)."""
    return bool(_SENSITIVE_NAME.search(key))


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` quoted for diagnostics, or :data:`MASK` when ``sensitive``."""
    return MASK if sensitive else repr(value)


def _parse_double_quoted(rest: str, line: int) -> tuple[str, str]:
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == "\\" and index + 1 < len(rest):
            following = rest[index + 1]
            chars.append(_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == '"':
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line}: unterminated double-quoted value")


def _split_value(rest: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    if rest.startswith('"'):
        value, remainder = _parse_double_quoted(rest, line)
    elif rest.startswith("'"):
        close = rest.find("'", 1)
        if close < 0:
            raise ValueError(f"line {line}: unterminated single-quoted value")
        value, remainder = rest[1:close], rest[close + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", rest)
        if match is None:
            return rest.strip(), ""
        return rest[: match.start()].strip(), rest[match.end() :]
    remainder = remainder.strip()
    if remainder and not remainder.startswith("#"):
        raise ValueError(f"line {line}: unexpected text after quoted value")
    return value, remainder[1:]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into ``{key: EnvEntry}`` in file order.

    Raises:
        ValueError: On a malformed line, an unterminated quote, an unknown
            ``type:`` annotation or a duplicated key.
    """
    entries: dict[str, EnvEntry] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT.match(stripped)
        if match is None:
            raise ValueError(f"line {number}: expected KEY=value")
        key = match.group(1)
        if key in entries:
            raise ValueError(f"line {number}: duplicate key {key!r}")
        value, comment = _split_value(match.group(2), number)
        annotation = _TYPE_ANNOTATION.search(comment)
        value_type = annotation.group(1).lower() if annotation else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {number}: unknown type {value_type!r} for {key!r}")
        entries[key] = EnvEntry(
            key=key,
            default=value,
            type=value_type,
            required=_OPTIONAL.search(comment) is None,
            line=number,
        )
    return entries


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return bool(_INT.match(value.strip()))
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return bool(value)
    return True


def check_env_contract(
    contract: Mapping[str, EnvEntry] | str, env: Mapping[str, str]
) -> list[EnvContractFinding]:
    """Validate ``env`` against ``contract`` (parsed entries or ``.env.example`` text).

    Reports required keys absent from ``env`` (:data:`MISSING`), keys in
    ``env`` the contract does not document (:data:`EXTRA`) and values that do
    not match their annotated type (:data:`TYPE_MISMATCH`).
    """
    entries = parse_env_example(contract) if isinstance(contract, str) else contract
    findings: list[EnvContractFinding] = []
    for key, entry in entries.items():
        if key not in env:
            if entry.required:
                findings.append(
                    EnvContractFinding(MISSING, key, f"{key}: required key is not set")
                )
            continue
        value = env[key]
        if not _matches_type(value, entry.type):
            shown = mask_value(value, entry.sensitive)
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH, key, f"{key}: expected {entry.type}, got {shown}"
                )
            )
    for key, value in env.items():
        if key not in entries:
            shown = mask_value(value, is_sensitive_name(key))
            findings.append(
                EnvContractFinding(
                    EXTRA, key, f"{key}: undocumented key (value {shown})"
                )
            )
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_findings(findings: list[EnvContractFinding]) -> str:
    """Render findings as one ``[kind] message`` line each, or ``ok`` when empty."""
    if not findings:
        return "ok"
    return "\n".join(f"[{finding.kind}] {finding.message}" for finding in findings)
