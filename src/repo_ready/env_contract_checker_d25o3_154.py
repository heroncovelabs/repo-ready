"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning a :class:`ContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=VALUE``, optionally prefixed with ``export``.
- Values may be unquoted, ``"double quoted"`` (``\\"`` and ``\\\\`` escapes) or
  ``'single quoted'`` (literal).  A ``#`` inside quotes is part of the value;
  in an unquoted value an inline comment starts at whitespace followed by ``#``.
- An inline comment may carry a type annotation, ``# type: int``, with one of
  :data:`TYPES` (``str`` is the default), and the word ``optional`` to mark the
  key as not required, e.g. ``DEBUG=false  # type: bool, optional``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
whose message names the line but never the value.

Diagnostics
-----------
Issues are ``missing`` (a required key is absent), ``extra`` (a key the
contract does not document) and ``type_mismatch``, sorted by kind in
:data:`KINDS` order and then by key.  Values of keys annotated ``secret`` or
with a sensitive name (see :func:`is_sensitive_key`) are replaced by
:data:`MASK` in every message, so raw secrets never appear in the output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "ContractIssue",
    "ContractReport",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_key",
    "parse_env_example",
]

TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
KINDS: tuple[str, ...] = ("missing", "extra", "type_mismatch")
#: Fixed-width replacement so the mask does not reveal the value's length.
MASK = "********"

_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}
_ENTRY = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = frozenset(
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
        "SALT",
        "SECRET",
        "TOKEN",
    }
)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    key: str
    example: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_key(self.key)


@dataclass(frozen=True)
class ContractIssue:
    """One contract violation; ``message`` never holds a sensitive value."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    issues: tuple[ContractIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    def format(self) -> str:
        """Return one ``kind: message`` line per issue."""
        return "\n".join(f"{issue.kind}: {issue.message}" for issue in self.issues)


def is_sensitive_key(key: str) -> bool:
    """Whether ``key`` names a secret, e.g. ``DB_PASSWORD`` or ``API_KEY``."""
    return any(part in _SENSITIVE_PARTS for part in key.upper().split("_"))


def _split_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Split a quoted value from the text after it; return ``(value, trailing)``."""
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
    """Return ``(value, inline_comment)`` for the text after ``=``."""
    if rest[:1] in ("'", '"'):
        value, trailing = _split_quoted(rest, line_no)
        trailing = trailing.strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, trailing[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        entry = _ENTRY.match(line)
        if entry is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        key, rest = entry.groups()
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(rest, line_no)
        annotation = _TYPE_ANNOTATION.search(comment)
        value_type = annotation.group(1).lower() if annotation else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for key {key!r}")
        specs[key] = EnvVarSpec(
            key=key,
            example=value,
            type=value_type,
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
        )
    return specs


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if value_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return bool(value)
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> ContractReport:
    """Validate ``candidate`` against ``specs`` from :func:`parse_env_example`."""
    issues: list[ContractIssue] = []
    for key, spec in specs.items():
        if key not in candidate:
            if spec.required:
                issues.append(ContractIssue("missing", key, f"required key {key!r} is missing"))
            continue
        value = candidate[key]
        if not _matches_type(value, spec.type):
            shown = MASK if spec.sensitive else repr(value)
            issues.append(
                ContractIssue(
                    "type_mismatch", key, f"key {key!r} expected {spec.type}, got {shown}"
                )
            )
    for key in candidate:
        if key not in specs:
            issues.append(
                ContractIssue("extra", key, f"key {key!r} is not documented in .env.example")
            )
    issues.sort(key=lambda issue: (_KIND_ORDER[issue.kind], issue.key))
    return ContractReport(tuple(issues))
