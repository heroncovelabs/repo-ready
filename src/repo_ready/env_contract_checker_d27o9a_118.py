"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvSpec`;
:func:`check_env_contract` validates a candidate mapping (for example a copy of
``os.environ``) against it and returns a sorted list of :class:`EnvFinding`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value`` with an optional ``export`` prefix.  Values may be
  unquoted, ``'single quoted'`` (literal) or ``"double quoted"`` (supporting
  ``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes).
- Text after an unquoted ``#`` preceded by whitespace (or after the closing
  quote of a quoted value) is an inline comment.  An inline comment may carry
  ``type: int``, ``type: bool``, ``type: url``, ``type: secret`` or
  ``type: str`` (the default), and the word ``optional`` to mark the key as
  not required: ``PORT=8000  # type: int, optional``.
- Malformed lines, duplicate keys and unknown types raise
  :class:`EnvContractParseError`.  Error messages cite the line number only,
  never the line content.

Findings
--------
Findings are sorted by kind in :data:`KINDS` order, then key:

- ``missing_key``: a required key is absent from the candidate;
- ``extra_key``: the candidate has a key the contract does not document;
- ``type_mismatch``: a value does not match the key's declared type.

Every value shown in a finding is passed through :func:`mask_value`: values of
``secret``-typed keys and of keys with a sensitive name (see
:data:`SENSITIVE_NAME`) are replaced by :data:`MASK`, and passwords embedded in
URLs are redacted, so raw secrets never appear in diagnostics.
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
    "SENSITIVE_NAME",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractParseError",
    "EnvFinding",
    "EnvSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
]

MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
#: Finding kinds, in report order.
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
#: Replacement shown for every sensitive value, independent of its length.
MASK = "***"
#: Key names matching this pattern are treated as sensitive.
SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|CREDENTIAL|PRIVATE|API_?KEY|ACCESS_?KEY|AUTH|SALT|COOKIE|SESSION",
    re.IGNORECASE,
)

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


class EnvContractParseError(ValueError):
    """Raised for a malformed ``.env.example`` line."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key: its declared type, example value and requirement."""

    key: str
    type: str = "str"
    example: str = ""
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive(self.key)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``value`` is already masked (``None`` if absent)."""

    kind: str
    key: str
    message: str
    value: str | None = None

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


def is_sensitive(key: str) -> bool:
    """Whether ``key`` names a value that must never be shown."""
    return SENSITIVE_NAME.search(key) is not None


def mask_value(value: str, *, sensitive: bool) -> str:
    """Return ``value`` safe for display.

    Sensitive values become :data:`MASK`; otherwise a password embedded in a
    URL (``scheme://user:password@host``) is replaced by :data:`MASK`.
    """
    if sensitive:
        return MASK
    try:
        parts = urlsplit(value)
    except ValueError:
        return value
    if parts.password is None:
        return value
    netloc = f"{parts.username or ''}:{MASK}@{parts.netloc.rpartition('@')[2]}"
    return parts._replace(netloc=netloc).geturl()


def _parse_double_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, remainder)`` for text starting with ``"``."""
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
    raise EnvContractParseError(f"line {line_no}: unterminated double-quoted value")


def _parse_value(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, inline_comment)`` for the text after ``=``."""
    rest = rest.strip()
    if rest.startswith(("'", '"')):
        if rest[0] == '"':
            value, remainder = _parse_double_quoted(rest, line_no)
        else:
            close = rest.find("'", 1)
            if close < 0:
                raise EnvContractParseError(f"line {line_no}: unterminated single-quoted value")
            value, remainder = rest[1:close], rest[close + 1 :]
        remainder = remainder.strip()
        if remainder and not remainder.startswith("#"):
            raise EnvContractParseError(f"line {line_no}: unexpected text after quoted value")
        return value, remainder[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into an ordered ``{key: EnvSpec}`` mapping.

    Raises:
        EnvContractParseError: For a line without ``=``, an invalid key name,
            an unterminated quote, a duplicate key or an unknown type.
    """
    specs: dict[str, EnvSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep:
            raise EnvContractParseError(f"line {line_no}: expected KEY=value")
        if not _KEY.fullmatch(key):
            raise EnvContractParseError(f"line {line_no}: invalid key name")
        if key in specs:
            raise EnvContractParseError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _parse_value(rest, line_no)
        annotation = _TYPE_ANNOTATION.search(comment)
        value_type = annotation.group(1).lower() if annotation else "str"
        if value_type not in TYPES:
            raise EnvContractParseError(f"line {line_no}: unknown type {value_type!r} for {key!r}")
        specs[key] = EnvSpec(
            key=key,
            type=value_type,
            example=value,
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
        )
    return specs


def _is_valid_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", parts.scheme)) and bool(parts.netloc)


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        return _is_valid_url(value.strip())
    if value_type == "secret":
        return value != ""
    return True


def check_env_contract(
    contract: str | Mapping[str, EnvSpec], candidate: Mapping[str, str]
) -> list[EnvFinding]:
    """Validate ``candidate`` against ``contract``.

    Args:
        contract: ``.env.example`` text or the result of :func:`parse_env_example`.
        candidate: The runtime mapping of key to string value.

    Returns:
        :class:`EnvFinding` objects sorted by kind (:data:`KINDS` order) and
        key.  Values in findings are masked with :func:`mask_value`.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    findings: list[EnvFinding] = []
    for key, spec in specs.items():
        if key not in candidate:
            if spec.required:
                findings.append(EnvFinding(MISSING_KEY, key, f"required key {key!r} is missing"))
            continue
        value = candidate[key]
        if not _matches_type(value, spec.type):
            shown = mask_value(value, sensitive=spec.sensitive)
            findings.append(
                EnvFinding(
                    TYPE_MISMATCH,
                    key,
                    f"key {key!r} expects type {spec.type}, got {shown!r}",
                    shown,
                )
            )
    for key in candidate:
        if key not in specs:
            shown = mask_value(candidate[key], sensitive=is_sensitive(key))
            findings.append(
                EnvFinding(EXTRA_KEY, key, f"key {key!r} is not documented in .env.example", shown)
            )
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings one per line, or ``"env contract OK"`` when there are none."""
    if not findings:
        return "env contract OK"
    return "\n".join(str(finding) for finding in findings)
