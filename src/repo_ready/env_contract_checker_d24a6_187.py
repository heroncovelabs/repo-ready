"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into ordered :class:`EnvVarSpec` records and
:func:`check_env_contract` validates a candidate mapping (for example a copy of
``os.environ``) against them, returning an :class:`EnvContractReport`.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted (double quotes honour backslash escapes); an unquoted value ends
at a whitespace-preceded ``#``.  The trailing comment may carry annotations:

- ``type: int|bool|url|secret`` declares the value type (``secret`` accepts
  any non-empty string; untyped values accept any string);
- the word ``optional`` makes the key optional; keys are required otherwise.

A malformed line, unknown type or duplicate key raises :class:`ValueError`
whose message cites only the line number, never the line content.

Masking
-------
Values of ``secret``-typed keys and of keys whose name looks sensitive (see
:data:`SENSITIVE_NAME`) are replaced by :data:`MASK` in every finding message,
so raw secrets never appear in diagnostics.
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
    "EnvContractFinding",
    "EnvContractReport",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive",
    "parse_env_example",
]

#: Supported annotation types.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)

#: Replacement shown for every masked value; it does not reveal the length.
MASK = "******"

#: Key names matching this pattern are treated as secrets regardless of type.
SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH",
    re.IGNORECASE,
)

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?[0-9]+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    default: str
    type: str | None
    required: bool
    line: int

    @property
    def secret(self) -> bool:
        """Whether values of this variable must be masked."""
        return self.type == "secret" or is_sensitive(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """A single contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted findings produced by :func:`check_env_contract`."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        """Return one ``kind key: message`` line per finding."""
        return "\n".join(f"{f.kind} {f.key}: {f.message}" for f in self.findings)


def is_sensitive(name: str) -> bool:
    """Return whether ``name`` looks like it holds a secret."""
    return SENSITIVE_NAME.search(name) is not None


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(rest.strip(), lineno)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else None
        if value_type is not None and value_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            default=value,
            type=value_type,
            required=_OPTIONAL.search(comment) is None,
            line=lineno,
        )
    return specs


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` against ``specs`` (from :func:`parse_env_example`)."""
    findings: list[EnvContractFinding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(
                    EnvContractFinding(MISSING_KEY, name, "required key is not set")
                )
            continue
        value = candidate[name]
        if spec.type is not None and not _matches_type(value, spec.type):
            shown = MASK if spec.secret else repr(value)
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH, name, f"expected {spec.type}, got {shown}"
                )
            )
    for name in candidate:
        if name not in specs:
            shown = MASK if is_sensitive(name) else repr(candidate[name])
            findings.append(
                EnvContractFinding(
                    EXTRA_KEY, name, f"undocumented key (value {shown})"
                )
            )
    findings.sort(key=lambda f: (KINDS.index(f.kind), f.key))
    return EnvContractReport(tuple(findings))


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into its value and trailing comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        i = 1
        while i < len(rest) and rest[i] != quote:
            if quote == '"' and rest[i] == "\\" and i + 1 < len(rest):
                i += 1
                chars.append(_ESCAPES.get(rest[i], "\\" + rest[i]))
            else:
                chars.append(rest[i])
            i += 1
        if i >= len(rest):
            raise ValueError(f"line {lineno}: unterminated quoted value")
        tail = rest[i + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), tail[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    return value != ""
