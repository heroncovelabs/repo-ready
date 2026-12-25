"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a sorted list of :class:`EnvFinding`:

- ``missing``: a required key that the candidate does not define;
- ``extra``: a candidate key that the contract does not document;
- ``type_mismatch``: a value that does not satisfy the key's declared type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``'single-quoted'`` (taken literally) or ``"double-quoted"`` (``\\"``,
``\\\\`` and ``\\n`` escapes are decoded); a ``#`` inside quotes is part of the
value.  Text after an unquoted ``#`` is an inline comment, which may carry a
type annotation and an ``optional`` marker::

    PORT=8080            # type: int
    DEBUG=false          # type: bool, optional
    API_URL="https://example.invalid/v1"  # type: url
    DB_PASSWORD=         # type: secret

Supported types are ``str`` (the default), ``int``, ``bool``, ``url`` and
``secret``.  Keys are required unless marked ``optional``.  Malformed lines,
unknown types and duplicate keys raise :class:`ValueError` naming the line.

Masking
-------
Values of keys annotated ``secret`` or whose name looks sensitive (it contains
a token such as ``PASSWORD``, ``TOKEN``, ``SECRET`` or ``KEY``) are replaced by
:data:`MASK` in every diagnostic, so neither the raw value nor its length is
ever reported.  Example defaults are never included in diagnostics either.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "******"
SUPPORTED_TYPES = frozenset({"str", "int", "bool", "url", "secret"})

_SENSITIVE_TOKENS = frozenset(
    {
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT_RE = re.compile(r"[+-]?\d+")
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ASSIGNMENT_RE = re.compile(r"(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)")
_TYPE_RE = re.compile(r"\btype\s*:\s*(?P<type>[A-Za-z]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True, order=True)
class EnvFinding:
    """One contract violation; ``message`` never contains a sensitive value."""

    key: str
    kind: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` contains a token that suggests a secret value."""
    tokens = re.split(r"[^A-Za-z0-9]+", name.upper())
    return any(token in _SENSITIVE_TOKENS for token in tokens)


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        i = 1
        while i < len(rest):
            char = rest[i]
            if char == quote:
                break
            if quote == '"' and char == "\\" and i + 1 < len(rest):
                i += 1
                char = _DOUBLE_QUOTE_ESCAPES.get(rest[i], "\\" + rest[i])
            chars.append(char)
            i += 1
        else:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        trailing = rest[i + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), trailing[1:]
    value, _, comment = rest.partition("#")
    return value.strip(), comment


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT_RE.fullmatch(line)
        if match is None or not _KEY_RE.fullmatch(match["key"]):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        key = match["key"]
        if key in specs:
            raise ValueError(
                f"line {line_no}: duplicate key {key!r} (first defined on line {specs[key].line})"
            )
        value, comment = _split_value(match["rest"], line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match["type"].lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {key!r}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=line_no,
            default=value,
        )
    return specs


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> list[EnvFinding]:
    """Validate ``candidate`` against ``contract`` (``.env.example`` text or parsed specs)."""
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"candidate keys and values must be strings, got key {key!r}")

    findings: list[EnvFinding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(
                    EnvFinding(name, "missing", f"{name}: required key is not set")
                )
            continue
        value = candidate[name]
        if not _matches_type(value, spec.type):
            findings.append(
                EnvFinding(
                    name,
                    "type_mismatch",
                    f"{name}: expected {spec.type}, got {_display(value, spec.sensitive)}",
                )
            )
    for name in candidate.keys() - specs.keys():
        value = _display(candidate[name], is_sensitive_name(name))
        findings.append(
            EnvFinding(name, "extra", f"{name}: undocumented key (value {value})")
        )
    return sorted(findings)


def format_findings(findings: Iterable[EnvFinding]) -> str:
    """Render findings as one ``kind: message`` line each."""
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
