"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of
:class:`EnvVarSpec`; :func:`check_env_contract` validates a candidate mapping
(for example ``os.environ``) against it and returns a :class:`ContractReport`
whose findings are sorted by key and kind.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value`` with an optional leading ``export``.  Keys must
  match ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes).  An
  unquoted value ends at the first `` #``.
- A trailing comment may carry annotations separated by commas or whitespace:
  ``# type: int`` (one of ``str``, ``int``, ``bool``, ``url``, ``secret``;
  default ``str``) and ``optional``.  Every key is required unless annotated
  ``optional``.

Malformed lines and unknown types raise :class:`ValueError` naming the line
number; the offending text is not echoed, so example values never leak.

Findings
--------
- ``missing_key``: a required key is absent from the candidate;
- ``undocumented_key``: the candidate holds a key the contract does not list;
- ``type_mismatch``: a documented key's value does not match its type.

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name contains
one of :data:`SENSITIVE_NAME_PARTS`.  Sensitive values are rendered as
:data:`MASK` in every message, whatever their length.  Messages for
undocumented keys never include the value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SENSITIVE_NAME_PARTS",
    "SUPPORTED_TYPES",
    "ContractReport",
    "EnvVarSpec",
    "Finding",
    "check_env_contract",
    "format_report",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
]

MASK = "****"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_NAME_PARTS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PWD",
    "TOKEN",
    "API_KEY",
    "APIKEY",
    "PRIVATE_KEY",
    "ACCESS_KEY",
    "CREDENTIAL",
    "AUTH",
    "DSN",
)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    example: str = ""
    line: int = 0


@dataclass(frozen=True, order=True)
class Finding:
    """A single contract violation; ``message`` is already masked."""

    key: str
    kind: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """The sorted findings of one contract check."""

    findings: tuple[Finding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.findings

    def by_kind(self, kind: str) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.kind == kind)


def is_sensitive(name: str, spec: EnvVarSpec | None = None) -> bool:
    """Return whether the value of ``name`` must be masked."""
    if spec is not None and spec.type == "secret":
        return True
    upper = name.upper()
    return any(part in upper for part in SENSITIVE_NAME_PARTS)


def mask_value(name: str, value: str, spec: EnvVarSpec | None = None) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when sensitive."""
    return MASK if is_sensitive(name, spec) else repr(value)


def _parse_double_quoted(rest: str, lineno: int) -> tuple[str, str]:
    chars: list[str] = []
    i = 1
    while i < len(rest):
        ch = rest[i]
        if ch == "\\" and i + 1 < len(rest):
            nxt = rest[i + 1]
            chars.append(_ESCAPES.get(nxt, "\\" + nxt))
            i += 2
            continue
        if ch == '"':
            return "".join(chars), rest[i + 1 :]
        chars.append(ch)
        i += 1
    raise ValueError(f"line {lineno}: unterminated double-quoted value")


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    rest = rest.strip()
    if rest.startswith('"'):
        value, tail = _parse_double_quoted(rest, lineno)
    elif rest.startswith("'"):
        end = rest.find("'", 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated single-quoted value")
        value, tail = rest[1:end], rest[end + 1 :]
    else:
        if rest.startswith("#"):
            return "", rest[1:]
        match = re.search(r"\s#", rest)
        if match is None:
            return rest, ""
        return rest[: match.start()].rstrip(), rest[match.end() :]
    tail = tail.strip()
    if tail and not tail.startswith("#"):
        raise ValueError(f"line {lineno}: unexpected text after quoted value")
    return value, tail[1:]


def _parse_annotations(comment: str, lineno: int) -> tuple[str, bool]:
    var_type = "str"
    required = True
    type_match = re.search(r"\btype\s*:\s*([A-Za-z]+)", comment)
    if type_match is not None:
        var_type = type_match.group(1).lower()
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(
                f"line {lineno}: unknown type {var_type!r}; "
                f"expected one of {', '.join(SUPPORTED_TYPES)}"
            )
    if re.search(r"\boptional\b", comment, re.IGNORECASE):
        required = False
    return var_type, required


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.fullmatch(name):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(rest, lineno)
        var_type, required = _parse_annotations(comment, lineno)
        specs[name] = EnvVarSpec(name, var_type, required, value, lineno)
    return specs


def _matches_type(var_type: str, value: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme.isalpha() and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> ContractReport:
    """Validate ``candidate`` against ``specs`` and return sorted findings."""
    findings: list[Finding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(
                    Finding(name, "missing_key", f"{name}: required key is missing")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be a string")
        if not _matches_type(spec.type, value):
            shown = mask_value(name, value, spec)
            findings.append(
                Finding(
                    name,
                    "type_mismatch",
                    f"{name}: expected {spec.type}, got {shown}",
                )
            )
    for name in candidate:
        if name not in specs:
            findings.append(
                Finding(
                    name,
                    "undocumented_key",
                    f"{name}: key is not documented in .env.example",
                )
            )
    return ContractReport(tuple(sorted(findings)))


def format_report(report: ContractReport) -> str:
    """Render ``report`` as one line per finding (messages are pre-masked)."""
    if report.ok:
        return "env contract: OK"
    lines = [f"env contract: {len(report.findings)} problem(s)"]
    lines.extend(f"- [{f.kind}] {f.message}" for f in report.findings)
    return "\n".join(lines)
