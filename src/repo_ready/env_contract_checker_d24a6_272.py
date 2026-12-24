"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`;
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it and returns a sorted list of :class:`EnvFinding`:

- ``missing``: a required key is absent from the candidate mapping;
- ``undocumented``: the candidate mapping holds a key the contract lacks;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare
(an inline comment starts at a ``#`` preceded by whitespace), single-quoted
(taken literally) or double-quoted (``\\"``, ``\\\\`` and ``\\n`` escapes).
An inline comment may carry a type annotation and an ``optional`` marker::

    PORT=8080            # type: int
    DEBUG=false          # type: bool, optional
    API_URL="https://example.invalid"  # type: url
    API_TOKEN=           # type: secret

Supported types are ``int``, ``bool``, ``url`` and ``secret`` (any non-empty
value); a key without an annotation accepts any string.  Every key is required
unless its comment says ``optional``.  Malformed lines, unknown types and
duplicate keys raise :class:`ValueError` naming the line number.

Masking
-------
Values of keys annotated ``secret`` or whose name looks sensitive (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` in every diagnostic,
so raw secret values never appear in findings or formatted reports.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

MASK = "****"
SUPPORTED_TYPES = frozenset({"int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_TOKENS = frozenset(
    {
        "SECRET",
        "PASSWORD",
        "PASSWD",
        "PWD",
        "TOKEN",
        "KEY",
        "APIKEY",
        "CREDENTIAL",
        "CREDENTIALS",
        "AUTH",
        "PRIVATE",
        "SALT",
        "SIGNATURE",
    }
)
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    default: str = field(repr=False)
    type: str | None
    required: bool
    line: int

    @property
    def is_secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``message`` never holds a raw secret value."""

    kind: str
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` contains a sensitive token such as ``TOKEN``."""
    return any(token in _SENSITIVE_TOKENS for token in name.upper().split("_"))


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {number}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {number}: duplicate key {key}")
        value, comment = _split_value(rest.strip(), number)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else None
        if var_type is not None and var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {number}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            default=value,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=number,
        )
    return specs


def _split_value(rest: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into the value and its inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest) and rest[index] != quote:
            char = rest[index]
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                escaped = rest[index + 1]
                char = _DOUBLE_QUOTE_ESCAPES.get(escaped, "\\" + escaped)
                index += 1
            chars.append(char)
            index += 1
        if index >= len(rest):
            raise ValueError(f"line {number}: unterminated quoted value")
        tail = rest[index + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return "".join(chars), tail[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _matches_type(value: str, var_type: str | None) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(parts.scheme.isalpha() and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def _display(value: str, secret: bool) -> str:
    return MASK if secret else repr(value)


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec],
    candidate: Mapping[str, str],
) -> list[EnvFinding]:
    """Validate ``candidate`` against a contract (specs or ``.env.example`` text).

    Findings are sorted by key, then kind, so the output is deterministic.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    findings: list[EnvFinding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(
                    EnvFinding("missing", name, f"{name}: required key is missing")
                )
            continue
        value = candidate[name]
        if not _matches_type(value, spec.type):
            shown = _display(value, spec.is_secret)
            findings.append(
                EnvFinding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown}",
                )
            )
    for name in candidate:
        if name not in specs:
            findings.append(
                EnvFinding(
                    "undocumented",
                    name,
                    f"{name}: key is not documented in .env.example",
                )
            )
    return sorted(findings, key=lambda finding: (finding.key, finding.kind))


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings as one ``kind: message`` line each."""
    if not findings:
        return "env contract OK"
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
