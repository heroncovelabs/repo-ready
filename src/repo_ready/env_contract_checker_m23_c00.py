"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`;
:func:`check_env_contract` compares a candidate mapping (for example a copy of
``os.environ``) with it and returns sorted :class:`EnvContractFinding` items.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=value``, optionally prefixed with ``export``.
- A value may be wrapped in single or double quotes; a ``#`` inside quotes is
  part of the value.  Double-quoted values honour ``\\"`` and ``\\\\`` escapes.
- An unquoted value ends at the first ``#`` preceded by whitespace (or at a
  leading ``#``); the rest of the line is an inline comment.
- An inline comment may carry an annotation ``type: int|bool|url|secret`` and
  the word ``optional``, e.g. ``PORT=8080  # type: int, optional``.  Keys are
  required unless marked optional; keys without a type accept any string.

Findings
--------
- ``missing_key``: a required key is absent from the candidate;
- ``extra_key``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

Findings are sorted by kind (in :data:`KINDS` order) and key.  Values of keys
annotated ``secret`` or with a sensitive name (see :func:`is_sensitive_name`)
are always shown as :data:`MASK`, so raw secrets never reach a message.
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
    "EnvContractFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported type annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement shown for every masked value; it never reveals the length.
MASK = "***"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH|SESSION|SALT",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key: its example default, type annotation and flags."""

    key: str
    default: str
    type: str | None = None
    required: bool = True

    @property
    def secret(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; ``message`` never holds an unmasked secret."""

    kind: str
    key: str
    message: str


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` looks like it holds a credential (``DB_PASSWORD``, ``API_TOKEN``...)."""
    return _SENSITIVE_NAME.search(key) is not None


def mask_value(value: str, secret: bool) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when ``secret``."""
    return MASK if secret else repr(value)


def _split_value(raw: str, line_number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    raw = raw.lstrip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        index = 1
        while index < len(raw):
            char = raw[index]
            if quote == '"' and char == "\\" and raw[index + 1 : index + 2] in ('"', "\\"):
                chars.append(raw[index + 1])
                index += 2
                continue
            if char == quote:
                rest = raw[index + 1 :].strip()
                if rest and not rest.startswith("#"):
                    raise ValueError(f"line {line_number}: unexpected text after quoted value")
                return "".join(chars), rest[1:]
            chars.append(char)
            index += 1
        raise ValueError(f"line {line_number}: unterminated quoted value")
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a line without ``=``, an invalid or duplicate key, an
            unterminated quote or an unknown type annotation.  Messages cite
            the line number only, never the value.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {line_number}: expected KEY=value")
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {line_number}: invalid key {key!r}")
        if key in specs:
            raise ValueError(f"line {line_number}: duplicate key {key!r}")
        value, comment = _split_value(raw_value, line_number)
        type_match = _TYPE_ANNOTATION.search(comment)
        type_name = type_match.group(1).lower() if type_match else None
        if type_name is not None and type_name not in TYPES:
            raise ValueError(f"line {line_number}: unknown type {type_name!r} for {key!r}")
        specs[key] = EnvVarSpec(
            key=key,
            default=value,
            type=type_name,
            required=_OPTIONAL.search(comment) is None,
        )
    return specs


def _matches_type(value: str, type_name: str | None) -> bool:
    if type_name == "int":
        return _INT.fullmatch(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOLS
    if type_name == "url":
        parts = urlsplit(value.strip())
        return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", parts.scheme) and parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def check_env_contract(
    contract: Mapping[str, EnvVarSpec] | str, candidate: Mapping[str, str]
) -> list[EnvContractFinding]:
    """Validate ``candidate`` against ``contract``.

    Args:
        contract: Specs from :func:`parse_env_example`, or ``.env.example`` text.
        candidate: The runtime mapping of key to string value.

    Returns:
        Findings sorted by kind (:data:`KINDS` order) and key.

    Raises:
        TypeError: When a candidate key or value is not a string.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    findings: list[EnvContractFinding] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
        spec = specs.get(key)
        if spec is None:
            shown = mask_value(value, is_sensitive_name(key))
            findings.append(
                EnvContractFinding(EXTRA_KEY, key, f"{key} is not documented (value {shown})")
            )
        elif not _matches_type(value, spec.type):
            shown = mask_value(value, spec.secret)
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH, key, f"{key} expected type {spec.type}, got {shown}"
                )
            )
    for key, spec in specs.items():
        if spec.required and key not in candidate:
            findings.append(EnvContractFinding(MISSING_KEY, key, f"{key} is required but missing"))
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_findings(findings: list[EnvContractFinding]) -> str:
    """Render findings one per line as ``kind: message``; ``""`` when there are none."""
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
