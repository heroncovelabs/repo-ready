"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=VALUE``, optionally prefixed with ``export``.
  ``KEY`` must match ``[A-Za-z_][A-Za-z0-9_]*``.
- ``VALUE`` may be unquoted, ``"double quoted"`` (``\\"``, ``\\\\``, ``\\n``
  and ``\\t`` escapes are decoded) or ``'single quoted'`` (taken literally).
- An inline comment follows a quoted value, or starts at a ``#`` that begins
  an unquoted value or is preceded by whitespace.  ``type: int|bool|url|secret``
  in it sets the value type, and the word ``optional`` marks the key as not
  required: ``PORT=8000  # type: int, optional``.

Malformed lines raise :class:`ValueError` naming the line number only, never
the line content.

Validation
----------
A finding is one of :data:`KINDS`: a required key absent from the candidate
(``missing_key``), a candidate key the example does not document
(``extra_key``) or a value that does not match its declared type
(``type_mismatch``).  ``int`` accepts optionally signed decimal integers,
``bool`` accepts ``true/false/1/0/yes/no/on/off`` (any case), ``url`` needs a
scheme and a host, and ``secret`` accepts any string.  Findings are sorted by
kind in :data:`KINDS` order, then key.

Masking
-------
Values of keys annotated ``type: secret`` or with a sensitive name (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` in every finding and
report line.  Extra-key findings never include the value at all.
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
    "TYPE_MISMATCH",
    "TYPES",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported ``# type:`` annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement shown instead of any sensitive value.
MASK = "******"

_LINE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|CREDENTIAL|PRIVATE|API_?KEY|ACCESS_?KEY|AUTH|COOKIE|SESSION|SALT",
    re.IGNORECASE,
)
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file.

    ``example`` is the documented sample value; it is left out of ``repr`` so
    sample secrets never end up in logs.
    """

    name: str
    type: str | None = None
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def secret(self) -> bool:
        """Whether values of this key must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; ``message`` never holds a raw sensitive value."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted findings of :func:`check_env_contract`."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        """Return one ``kind: message`` line per finding, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a secret (``DB_PASSWORD``, ``API_KEY``...)."""
    return bool(_SENSITIVE_NAME.search(name))


def _parse_double_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Decode a ``"..."`` value; return ``(value, text after the closing quote)``."""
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
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, inline comment)`` for the text after ``=``."""
    if rest.startswith('"'):
        value, tail = _parse_double_quoted(rest, line_no)
    elif rest.startswith("'"):
        close = rest.find("'", 1)
        if close < 0:
            raise ValueError(f"line {line_no}: unterminated single-quoted value")
        value, tail = rest[1:close], rest[close + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", rest)
        if match is None:
            return rest.strip(), ""
        return rest[: match.start()].strip(), rest[match.end() :].strip()
    tail = tail.strip()
    if tail and not tail.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value")
    return value, tail[1:].strip()


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an unterminated quote, an unknown
            ``type:`` annotation or a duplicated key.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE.match(line)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        name, rest = match.groups()
        if name in specs:
            raise ValueError(f"line {line_no}: duplicate key {name!r}")
        value, comment = _split_value(rest, line_no)
        annotation = _TYPE_ANNOTATION.search(comment)
        value_type = annotation.group(1).lower() if annotation else None
        if value_type is not None and value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {annotation.group(1)!r} for {name!r}")
        specs[name] = EnvVarSpec(
            name=name,
            type=value_type,
            required=not _OPTIONAL.search(comment),
            line=line_no,
            example=value,
        )
    return specs


def _matches_type(value: str, value_type: str | None) -> bool:
    if value_type == "int":
        return bool(_INT.match(value.strip()))
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` against ``contract``.

    Args:
        contract: ``.env.example`` text or the result of :func:`parse_env_example`.
        candidate: The runtime mapping to check, e.g. ``dict(os.environ)``.

    Raises:
        TypeError: When a candidate key or value is not a string.
        ValueError: When ``contract`` text is malformed.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    findings: list[EnvContractFinding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(
                    EnvContractFinding(MISSING_KEY, name, f"{name} is required but not set")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value of {name!r} must be a string, got {type(value).__name__}")
        if not _matches_type(value, spec.type):
            shown = MASK if spec.secret else repr(value)
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH, name, f"{name} must be of type {spec.type}, got {shown}"
                )
            )
    for name in candidate:
        if not isinstance(name, str):
            raise TypeError(f"candidate keys must be strings, got {type(name).__name__}")
        if name not in specs:
            findings.append(
                EnvContractFinding(EXTRA_KEY, name, f"{name} is set but not documented in .env.example")
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return EnvContractReport(tuple(findings))
