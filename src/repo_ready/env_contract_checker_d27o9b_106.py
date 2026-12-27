"""Deterministic ``.env.example`` versus runtime environment contract checker.

Pure standard library.  :func:`parse_env_example` reads a ``.env.example``
text into an :class:`EnvContract`; :func:`check_env_contract` compares a
candidate mapping (for example ``os.environ`` or a parsed ``.env``) with that
contract and reports missing required keys, undocumented extra keys and type
mismatches.

Example::

    example = '''
    # Database
    DATABASE_URL=https://db.internal  # type: url
    PORT=8080                         # type: int
    DEBUG=false                       # type: bool
    API_TOKEN=                        # type: secret
    '''

Syntax
------
* Blank lines and lines whose first non-blank character is ``#`` are ignored.
* ``KEY=value`` lines; an optional leading ``export `` is accepted.
* Values may be single- or double-quoted (no escape sequences).  Unquoted
  values end at an inline comment, i.e. a ``#`` preceded by whitespace.
* An inline comment may carry ``type: int|bool|url|secret`` (no annotation
  means any text) and/or the word ``required`` or ``optional``.

Required keys
-------------
A key is required when its example value is empty, unless the inline comment
says ``optional``; ``required`` forces a required key even with a default.

Secrets
-------
A key is secret when it is annotated ``type: secret`` or its name looks
sensitive (contains ``SECRET``, ``TOKEN``, ``PASSWORD``, ``PASSWD``,
``API_KEY``, ``APIKEY``, ``PRIVATE_KEY``, ``CREDENTIAL`` or ``AUTH``,
case-insensitively).  Values of secret keys never appear in any
diagnostic: they are replaced by :data:`MASK`.  Diagnostics never include the
example's default values either.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "ENV_TYPES",
    "EnvContractError",
    "EnvVarSpec",
    "EnvContract",
    "ContractFinding",
    "ContractReport",
    "parse_env_example",
    "check_env_contract",
    "is_sensitive_name",
]

MASK = "********"
ENV_TYPES = ("int", "bool", "url", "secret")

FindingKind = Literal["missing_required", "extra_undocumented", "type_mismatch"]

_SENSITIVE_MARKERS = (
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "API_KEY",
    "APIKEY",
    "PRIVATE_KEY",
    "CREDENTIAL",
    "AUTH",
)
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]*$")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_FLAG_RE = re.compile(r"\b(required|optional)\b", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_KIND_ORDER = {"missing_required": 0, "extra_undocumented": 1, "type_mismatch": 2}


class EnvContractError(ValueError):
    """Raised when an ``.env.example`` text cannot be parsed.

    Messages cite line numbers and key names only, never values.
    """


def is_sensitive_name(name: str) -> bool:
    """Return True when an environment variable name looks sensitive."""
    upper = name.upper()
    return any(marker in upper for marker in _SENSITIVE_MARKERS)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    default: str
    type: str | None
    required: bool
    secret: bool
    line: int


@dataclass(frozen=True)
class EnvContract:
    """Parsed ``.env.example``: variables keyed by name, in file order."""

    variables: Mapping[str, EnvVarSpec]

    def __contains__(self, name: object) -> bool:
        return name in self.variables

    def __len__(self) -> int:
        return len(self.variables)


@dataclass(frozen=True)
class ContractFinding:
    """One contract violation.  ``message`` never contains a secret value."""

    kind: FindingKind
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`."""

    findings: tuple[ContractFinding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        """Return a deterministic, masked, human-readable summary."""
        if self.ok:
            return "env contract: OK"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"- [{f.kind}] {f.key}: {f.message}" for f in self.findings)
        return "\n".join(lines)


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, inline comment)."""
    text = raw.strip()
    if text[:1] in ("'", '"'):
        quote = text[0]
        end = text.find(quote, 1)
        if end < 0:
            raise EnvContractError(f"line {line_no}: unterminated quoted value")
        rest = text[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvContractError(
                f"line {line_no}: unexpected text after quoted value"
            )
        return text[1:end], rest[1:] if rest else ""
    match = re.search(r"\s#", raw)
    if match is None:
        return text, ""
    return raw[: match.start()].strip(), raw[match.end() :]


def _parse_annotations(comment: str, line_no: int) -> tuple[str | None, bool | None]:
    """Return (type, required-override) from an inline comment."""
    type_name: str | None = None
    match = _TYPE_RE.search(comment)
    if match:
        type_name = match.group(1).lower()
        if type_name not in ENV_TYPES:
            raise EnvContractError(
                f"line {line_no}: unknown type annotation {match.group(1)!r}; "
                f"expected one of {'|'.join(ENV_TYPES)}"
            )
    override: bool | None = None
    flag = _FLAG_RE.search(comment)
    if flag:
        override = flag.group(1).lower() == "required"
    return type_name, override


def parse_env_example(text: str) -> EnvContract:
    """Parse ``.env.example`` text into an :class:`EnvContract`.

    Raises :class:`EnvContractError` on malformed lines, unknown type
    annotations or duplicate keys.
    """
    variables: dict[str, EnvVarSpec] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        name, sep, raw_value = stripped.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.match(name):
            raise EnvContractError(f"line {line_no}: expected KEY=value")
        if name in variables:
            raise EnvContractError(f"line {line_no}: duplicate key {name}")
        value, comment = _split_value(raw_value, line_no)
        type_name, override = _parse_annotations(comment, line_no)
        required = override if override is not None else value == ""
        secret = type_name == "secret" or is_sensitive_name(name)
        variables[name] = EnvVarSpec(
            name=name,
            default=value,
            type=type_name,
            required=required,
            secret=secret,
            line=line_no,
        )
    return EnvContract(variables=variables)


def _type_error(type_name: str, value: str) -> str | None:
    """Return an error description, or None when ``value`` fits ``type_name``."""
    if type_name == "int":
        return None if _INT_RE.match(value) else "expected an integer"
    if type_name == "bool":
        if value.lower() in _BOOL_WORDS:
            return None
        return "expected a boolean (true/false/1/0/yes/no/on/off)"
    if type_name == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return "expected a URL"
        if parts.scheme and parts.netloc and re.match(r"^[A-Za-z][A-Za-z0-9+.\-]*$", parts.scheme):
            return None
        return "expected a URL with scheme and host"
    if type_name == "secret":
        return None if value.strip() else "expected a non-empty secret"
    return None


def _display(spec: EnvVarSpec, value: str) -> str:
    return MASK if spec.secret else repr(value)


def check_env_contract(
    contract: EnvContract, candidate: Mapping[str, object]
) -> ContractReport:
    """Compare ``candidate`` with ``contract``.

    Values are coerced with ``str``; an empty value counts as absent.  The
    findings are sorted by kind, then key, so output is deterministic.
    Secret values are masked in every message.
    """
    findings: list[ContractFinding] = []
    values: dict[str, str] = {}
    for key, raw in candidate.items():
        if raw is None:
            continue
        values[str(key)] = str(raw)

    for name, spec in contract.variables.items():
        value = values.get(name, "")
        if value == "":
            if spec.required:
                findings.append(
                    ContractFinding(
                        "missing_required", name, "required key is missing or empty"
                    )
                )
            continue
        if spec.type is None:
            continue
        problem = _type_error(spec.type, value)
        if problem is not None:
            shown = _display(spec, value)
            findings.append(
                ContractFinding(
                    "type_mismatch",
                    name,
                    f"{problem} (type {spec.type}), got {shown}",
                )
            )

    for name in values:
        if name not in contract.variables:
            findings.append(
                ContractFinding(
                    "extra_undocumented",
                    name,
                    "key is not documented in .env.example"
                    + (" (value masked: sensitive name)" if is_sensitive_name(name) else ""),
                )
            )

    findings.sort(key=lambda f: (_KIND_ORDER[f.kind], f.key))
    return ContractReport(findings=tuple(findings))
