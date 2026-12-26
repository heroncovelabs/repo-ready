"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a :class:`ContractReport` whose findings are
sorted by key and kind.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.
- Values may be unquoted, single-quoted (taken literally) or double-quoted
  (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes are decoded).
- An inline comment follows the value after whitespace and ``#``.  It may hold a
  type annotation, ``# type: int``, where the type is one of ``str`` (the
  default), ``int``, ``bool``, ``url`` or ``secret``, and the word ``optional``
  to mark the key as not required, e.g. ``# type: int, optional``.

Malformed lines, unknown types, unterminated quotes and duplicate keys raise
:class:`EnvExampleError` naming the offending line.

Findings
--------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate mapping holds a key the contract does not document;
- ``type_mismatch``: a present value does not match its annotated type.

Masking
-------
Diagnostics never carry raw values of secret-annotated keys or keys whose name
looks sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY`` ...): such values are
rendered as :data:`MASK`, which also hides their length.  Findings store only
the rendered message, so the raw value is not kept anywhere in the report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple, Union
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "MASK",
    "MISSING",
    "TYPE_MISMATCH",
    "TYPES",
    "ContractReport",
    "EnvContractFinding",
    "EnvExampleError",
    "EnvVarSpec",
    "check_env_contract",
    "format_report",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "parse_env_example_file",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
_KIND_ORDER = {MISSING: 0, EXTRA: 1, TYPE_MISMATCH: 2}

TYPES = ("str", "int", "bool", "url", "secret")
MASK = "****"

_ENTRY_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INLINE_COMMENT_RE = re.compile(r"(?:^|\s)#")
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_SENSITIVE_PARTS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "SESSION",
        "SIGNATURE",
        "TOKEN",
    }
)


class EnvExampleError(ValueError):
    """Raised when ``.env.example`` text cannot be parsed."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line
        self.reason = reason


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def is_secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    findings: Tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    parts = re.split(r"[^A-Z0-9]+", name.upper())
    return any(part in _SENSITIVE_PARTS for part in parts)


def mask_value(name: str, value: str, spec: Optional[EnvVarSpec] = None) -> str:
    """Render ``value`` for diagnostics, masking secrets and sensitive names."""
    if (spec is not None and spec.is_secret) or is_sensitive_name(name):
        return repr(MASK)
    return repr(value)


def _parse_double_quoted(rest: str, line: int) -> Tuple[str, str]:
    chars = []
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
    raise EnvExampleError(line, "unterminated double-quoted value")


def _split_value(rest: str, line: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline comment)``."""
    if rest[:1] in ('"', "'"):
        if rest[0] == '"':
            value, tail = _parse_double_quoted(rest, line)
        else:
            end = rest.find("'", 1)
            if end == -1:
                raise EnvExampleError(line, "unterminated single-quoted value")
            value, tail = rest[1:end], rest[end + 1 :]
        tail = tail.strip()
        if tail and not tail.startswith("#"):
            raise EnvExampleError(line, "unexpected text after quoted value")
        return value, tail[1:]
    match = _INLINE_COMMENT_RE.search(rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ENTRY_RE.match(stripped)
        if match is None:
            raise EnvExampleError(line_no, "expected KEY=value")
        name, rest = match.groups()
        if name in specs:
            raise EnvExampleError(line_no, f"duplicate key {name!r}")
        value, comment = _split_value(rest, line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise EnvExampleError(line_no, f"unknown type {var_type!r} for {name!r}")
        specs[name] = EnvVarSpec(
            name=name,
            default=value,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=line_no,
        )
    return specs


def parse_env_example_file(path: Union[str, Path]) -> Dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _type_error(var_type: str, value: str) -> Optional[str]:
    """Return why ``value`` is not a valid ``var_type``, or ``None``."""
    if var_type == "int" and not _INT_RE.match(value.strip()):
        return "expected an integer"
    if var_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected a boolean (true/false/1/0/yes/no/on/off)"
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            parts = None
        if parts is None or not parts.scheme or not parts.netloc:
            return "expected a URL with scheme and host"
    if var_type == "secret" and not value:
        return "expected a non-empty secret"
    return None


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> ContractReport:
    """Validate ``env`` against ``specs`` and return masked, sorted findings."""
    findings = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    EnvContractFinding(MISSING, name, f"required key {name!r} is missing")
                )
            continue
        value = env[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name!r} must be a string")
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = mask_value(name, value, spec)
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH,
                    name,
                    f"{name!r} ({spec.type}): {reason}, got {shown}",
                )
            )
    for name in env:
        if name not in specs:
            findings.append(
                EnvContractFinding(EXTRA, name, f"undocumented key {name!r}")
            )
    findings.sort(key=lambda finding: (finding.key, _KIND_ORDER[finding.kind]))
    return ContractReport(tuple(findings))


def format_report(report: ContractReport) -> str:
    """Render ``report`` as deterministic plain text."""
    if report.ok:
        return "env contract: OK"
    lines = [f"env contract: {len(report.findings)} problem(s)"]
    lines.extend(f"- [{f.kind}] {f.message}" for f in report.findings)
    return "\n".join(lines)
