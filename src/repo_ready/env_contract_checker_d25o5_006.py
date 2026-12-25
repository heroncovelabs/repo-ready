"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of
:class:`EnvVarSpec`; :func:`check_env_contract` validates a candidate mapping
(for example ``os.environ``) against it and returns an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value`` with an optional ``export`` prefix.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``; a duplicate key is an error.
- Values may be single- or double-quoted; a ``#`` inside quotes is part of the
  value.  Double-quoted values honour backslash escapes of ``"`` and ``\\``.
  An unquoted value ends at the first ``#`` preceded by whitespace, so
  ``KEY=  # type: int`` has an empty value; quote a value that starts with ``#``.
- An inline comment after the value may carry annotations:
  ``# type: int`` (one of :data:`TYPES`; ``str`` is the default), the word
  ``optional``, which makes the key not required, and the word ``secret``,
  which marks a value of another type as sensitive.  Example::

      PORT=8000            # type: int
      DEBUG=false          # type: bool, optional
      API_TOKEN="changeme" # type: secret
      PIN=0000             # type: int, secret

Findings
--------
Each :class:`EnvFinding` has ``kind`` (one of :data:`KINDS`), ``key`` and
``message``: ``missing`` for a required key absent from the candidate,
``extra`` for a candidate key the example does not document, and
``type_mismatch`` for a value that does not satisfy the declared type.
Findings are sorted by kind (in :data:`KINDS` order) and key.

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name
looks sensitive (see :func:`is_sensitive_name`).  Sensitive values are shown as
:data:`MASK` in every message, report and ``repr``; parse errors never quote
values at all.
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
    "EnvVarSpec",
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

#: Supported ``# type:`` annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Fixed replacement for sensitive values; it does not reveal their length.
MASK = "****"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENTRY = re.compile(r"(?:export\s+)?(?P<key>[^=\s]+)\s*=(?P<rest>.*)")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*(?P<type>[A-Za-z_]+)")
_OPTIONAL_ANNOTATION = re.compile(r"\boptional\b", re.IGNORECASE)
_SECRET_ANNOTATION = re.compile(r"\bsecret\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH|DSN"
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file.

    ``default`` is the example value; it is excluded from ``repr`` so a
    placeholder secret never leaks through logging of the spec.
    """

    name: str
    type: str = "str"
    required: bool = True
    secret: bool = False
    default: str = field(default="", repr=False)
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.secret or self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``message`` never contains a raw sensitive value."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`check_env_contract`."""

    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        """Return a human-readable report, one finding per line."""
        if self.ok:
            return "env contract satisfied"
        return "\n".join(str(finding) for finding in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``*_TOKEN``, ``DB_PASSWORD``...)."""
    return _SENSITIVE_NAME.search(name.upper()) is not None


def _split_value(rest: str, line_number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    rest = rest.lstrip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if quote == '"' and char == "\\" and rest[index + 1 : index + 2] in ('"', "\\"):
                chars.append(rest[index + 1])
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {line_number}: unterminated quoted value")
        tail = rest[index + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {line_number}: unexpected text after quoted value")
        return "".join(chars), tail[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an invalid or duplicate key, an
            unterminated quote or an unknown ``# type:`` annotation.  Messages
            cite the line number but never the value.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        entry = _ENTRY.fullmatch(line)
        if entry is None:
            raise ValueError(f"line {line_number}: expected KEY=value")
        key = entry.group("key")
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {line_number}: invalid key {key!r}")
        if key in specs:
            raise ValueError(f"line {line_number}: duplicate key {key!r}")
        value, comment = _split_value(entry.group("rest"), line_number)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group("type").lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_number}: unknown type {value_type!r} for {key!r}")
        specs[key] = EnvVarSpec(
            name=key,
            type=value_type,
            required=_OPTIONAL_ANNOTATION.search(comment) is None,
            secret=value_type == "secret" or _SECRET_ANNOTATION.search(comment) is not None,
            default=value,
            line=line_number,
        )
    return specs


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        parts = urlsplit(value.strip())
        return parts.scheme.isalpha() and bool(parts.netloc)
    if value_type == "secret":
        return bool(value.strip())
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``env`` against ``contract``.

    Args:
        contract: ``.env.example`` text or the result of :func:`parse_env_example`.
        env: The candidate runtime mapping, for example ``dict(os.environ)``.

    Returns:
        An :class:`EnvContractReport` whose findings are sorted by kind and key.

    Raises:
        TypeError: When an ``env`` value is not a string (the value is not quoted).
        ValueError: When ``contract`` text fails to parse.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    findings: list[EnvFinding] = []
    for key, value in env.items():
        if not isinstance(value, str):
            raise TypeError(f"env value for {key!r} must be a string, got {type(value).__name__}")
        spec = specs.get(key)
        if spec is None:
            shown = _display(value, is_sensitive_name(key))
            findings.append(
                EnvFinding(EXTRA, key, f"{key} is not documented in .env.example (value {shown})")
            )
        elif not _matches_type(value, spec.type):
            shown = _display(value, spec.sensitive)
            findings.append(
                EnvFinding(TYPE_MISMATCH, key, f"{key} expected {spec.type}, got {shown}")
            )
    for key, spec in specs.items():
        if spec.required and key not in env:
            findings.append(EnvFinding(MISSING, key, f"{key} is required but not set"))
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return EnvContractReport(tuple(findings))
