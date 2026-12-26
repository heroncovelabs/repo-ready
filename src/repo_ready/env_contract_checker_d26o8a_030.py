"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning a :class:`ContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=VALUE``, optionally prefixed with ``export``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes).
- An unquoted value ends at the first ``#`` preceded by whitespace; a quoted
  value may be followed by whitespace and a comment.
- The inline comment may carry a type annotation, ``# type: int``, where the
  type is one of :data:`TYPES` (``str`` when absent), and the word
  ``optional`` to mark the key as not required, e.g.
  ``# type: int, optional``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
whose message names the line number and key but never the value.

Diagnostics
-----------
Findings are ``missing`` (a required key is absent), ``extra`` (a key the
contract does not document) and ``type_mismatch`` (a value that does not parse
as the declared type).  They are sorted by kind in :data:`KINDS` order, then
key.  Values of ``secret``-typed keys and of keys with a sensitive-looking
name (see :func:`is_sensitive_name`) are replaced with :data:`MASK` in every
message, so raw secrets never appear in diagnostic output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "ContractReport",
    "EnvFinding",
    "EnvSpec",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types for ``# type:`` annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every masked value; fixed so the length never leaks.
MASK = "******"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT = re.compile(r"^export\s+")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIAL|AUTH|SESSION|COOKIE|SALT|SIGNATURE",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from a ``.env.example`` file.

    ``example`` holds the example value; it is excluded from ``repr`` so a
    documented secret placeholder never leaks into logs.
    """

    key: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvFinding:
    """One problem found by :func:`check_env_contract`."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Sorted findings of one contract check."""

    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        """Return one ``kind: message`` line per finding, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` looks like it names a secret (password, token, API key...)."""
    return _SENSITIVE_NAME.search(key) is not None


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` quoted for diagnostics, or :data:`MASK` when ``sensitive``."""
    return MASK if sensitive else repr(value)


def _parse_double_quoted(rest: str, line_no: int, key: str) -> tuple[str, str]:
    """Return ``(value, remainder)`` for text following an opening ``"``."""
    chars: list[str] = []
    index = 0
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
    raise ValueError(f"line {line_no}: unterminated quoted value for {key}")


def _split_value(raw: str, line_no: int, key: str) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        if raw[0] == '"':
            value, remainder = _parse_double_quoted(raw[1:], line_no, key)
        else:
            close = raw.find("'", 1)
            if close < 0:
                raise ValueError(f"line {line_no}: unterminated quoted value for {key}")
            value, remainder = raw[1:close], raw[close + 1 :]
        remainder = remainder.strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value for {key}")
        return value, remainder[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :]


def _parse_comment(comment: str, line_no: int, key: str) -> tuple[str, bool]:
    """Return ``(type, required)`` from an inline comment."""
    value_type = "str"
    match = _TYPE_ANNOTATION.search(comment)
    if match is not None:
        value_type = match.group(1).lower()
        if value_type not in TYPES:
            raise ValueError(
                f"line {line_no}: unknown type {match.group(1)!r} for {key}; "
                f"expected one of {', '.join(TYPES)}"
            )
    return value_type, _OPTIONAL.search(comment) is None


def parse_env_example(text: str) -> tuple[EnvSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order.

    Raises:
        ValueError: For a line that is not ``KEY=VALUE``, an invalid key, an
            unterminated quote, an unknown type or a duplicate key.
    """
    specs: list[EnvSpec] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        stripped = _EXPORT.sub("", stripped, count=1)
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if key in seen:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        seen.add(key)
        value, comment = _split_value(raw_value, line_no, key)
        value_type, required = _parse_comment(comment, line_no, key)
        specs.append(EnvSpec(key, value_type, required, line_no, value))
    return tuple(specs)


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return bool(value)
    return True


def _mismatch_message(spec: EnvSpec, value: str) -> str:
    if spec.type == "secret":
        return f"{spec.key} is declared secret but is empty"
    return f"{spec.key} must be {spec.type}, got {mask_value(value, spec.sensitive)}"


def check_env_contract(
    specs: Iterable[EnvSpec] | str, env: Mapping[str, str]
) -> ContractReport:
    """Validate ``env`` against ``specs`` (or raw ``.env.example`` text).

    Reports required keys missing from ``env``, keys in ``env`` the contract
    does not document, and values that do not parse as their declared type.
    Sensitive values are masked in every message.
    """
    if isinstance(specs, str):
        specs = parse_env_example(specs)
    documented = {spec.key: spec for spec in specs}
    findings: list[EnvFinding] = []
    for key, spec in documented.items():
        if key not in env:
            if spec.required:
                findings.append(EnvFinding(MISSING, key, f"required key {key} is not set"))
            continue
        value = env[key]
        if not _matches_type(value, spec.type):
            findings.append(EnvFinding(TYPE_MISMATCH, key, _mismatch_message(spec, value)))
    for key in env:
        if key not in documented:
            findings.append(
                EnvFinding(EXTRA, key, f"key {key} is not documented in .env.example")
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return ContractReport(tuple(findings))
