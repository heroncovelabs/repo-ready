"""Check a runtime environment mapping against an ``.env.example`` contract.

``parse_env_example(text)`` reads an ``.env.example`` file and returns an
``EnvContract``. Supported syntax:

- full-line comments (``#``) and blank lines;
- ``KEY=value``, optionally prefixed with ``export``;
- single- or double-quoted values (double quotes support ``\\"`` and ``\\\\``);
- trailing comments after whitespace, e.g. ``PORT=8080  # type: int``;
- inline type annotations ``# type: int|bool|url|secret`` in a trailing comment.

A key whose example value is empty is *required*; a key with a non-empty
example value is optional. Keys with no annotation accept any string. The
``secret`` type, and any key whose name looks sensitive (password, token,
secret, api key, ...), is always masked in diagnostics.

``check_env(contract, candidate)`` compares a candidate mapping with the
contract and reports missing required keys, extra undocumented keys and type
mismatches. ``ContractReport.render()`` formats the findings. Raw values of
secret or sensitive keys never appear in any finding, message or rendered
output; parse errors report only line numbers and reasons, never line text.

Only the Python standard library is used and results are deterministic
(findings are sorted by key, then kind).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "ContractError",
    "ContractReport",
    "EnvContract",
    "EnvSpec",
    "Finding",
    "check_env",
    "is_sensitive_key",
    "mask_value",
    "parse_env_example",
]

MASK = "********"
VALID_TYPES = frozenset({"int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_ANNOTATION_RE = re.compile(r"(?:^|\s)type:\s*([A-Za-z_]+)\b", re.IGNORECASE)
_INLINE_COMMENT_RE = re.compile(r"(?:^|\s)#")
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as sensitive.
_SENSITIVE_FRAGMENTS = (
    "accesskey",
    "apikey",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)


class ContractError(ValueError):
    """Raised when an ``.env.example`` file cannot be parsed. Messages carry no line text."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented variable from an ``.env.example`` file."""

    key: str
    example: str
    type: str | None
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_key(self.key)


@dataclass(frozen=True)
class EnvContract:
    """Documented variables keyed by name, in file order."""

    specs: Mapping[str, EnvSpec] = field(default_factory=dict)

    def __contains__(self, key: object) -> bool:
        return key in self.specs


@dataclass(frozen=True)
class Finding:
    """A single contract violation. ``shown`` is a masked or otherwise safe rendering of the value."""

    kind: str  # "missing" | "extra" | "type"
    key: str
    message: str
    shown: str | None = None

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


@dataclass(frozen=True)
class ContractReport:
    findings: tuple[Finding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        if self.ok:
            return "env contract: ok"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        for finding in self.findings:
            lines.append(f"  - {finding}")
        return "\n".join(lines)


def is_sensitive_key(key: str) -> bool:
    """True when a variable name suggests it holds a credential."""
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(value: str) -> str:
    """Return a fixed mask for any non-empty value, leaking neither length nor content."""
    return MASK if value else ""


def _parse_quoted(rest: str, quote: str, lineno: int) -> tuple[str, str]:
    """Parse a quoted value starting at ``rest[0]``; return (value, trailing text)."""
    chars: list[str] = []
    i = 1
    while i < len(rest):
        ch = rest[i]
        if quote == '"' and ch == "\\" and i + 1 < len(rest) and rest[i + 1] in '"\\':
            chars.append(rest[i + 1])
            i += 2
            continue
        if ch == quote:
            return "".join(chars), rest[i + 1 :]
        chars.append(ch)
        i += 1
    raise ContractError(f"line {lineno}: unterminated quoted value")


def _parse_annotation(comment: str, lineno: int) -> str | None:
    match = _TYPE_ANNOTATION_RE.search(comment)
    if match is None:
        return None
    declared = match.group(1).lower()
    if declared not in VALID_TYPES:
        raise ContractError(f"line {lineno}: unknown type annotation {declared!r}")
    return declared


def _parse_line(line: str, lineno: int) -> tuple[str, str, str | None]:
    body = line.strip()
    if body.startswith("export ") or body.startswith("export\t"):
        body = body[len("export") :].lstrip()
    key, sep, rest = body.partition("=")
    key = key.strip()
    if not sep:
        raise ContractError(f"line {lineno}: expected KEY=VALUE")
    if not _KEY_RE.match(key):
        raise ContractError(f"line {lineno}: invalid variable name")

    rest = rest.lstrip()
    if rest[:1] in ("'", '"'):
        value, tail = _parse_quoted(rest, rest[0], lineno)
        tail = tail.strip()
        if tail and not tail.startswith("#"):
            raise ContractError(f"line {lineno}: unexpected text after quoted value")
        comment = tail[1:] if tail else ""
    else:
        match = _INLINE_COMMENT_RE.search(rest)
        if match is None:
            value, comment = rest.rstrip(), ""
        else:
            value = rest[: match.start()].rstrip()
            comment = rest[match.end() :]
    return key, value, _parse_annotation(comment, lineno)


def parse_env_example(text: str) -> EnvContract:
    """Parse ``.env.example`` text into an ``EnvContract``.

    Raises ``ContractError`` on malformed lines, duplicate keys or unknown type annotations.
    """
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, value, declared = _parse_line(line, lineno)
        if key in specs:
            raise ContractError(f"line {lineno}: duplicate key {key!r}")
        specs[key] = EnvSpec(key=key, example=value, type=declared, required=value == "", line=lineno)
    return EnvContract(specs=specs)


def _type_problem(spec: EnvSpec, value: str) -> str | None:
    """Return a reason the value breaks the declared type, or None when it is acceptable."""
    if spec.type is None or spec.type == "secret":
        return None
    if spec.type == "int":
        return None if _INT_RE.match(value) else "expected int"
    if spec.type == "bool":
        return None if value.lower() in _BOOL_VALUES else "expected bool"
    if spec.type == "url":
        try:
            parts = urlsplit(value)
            port_ok = parts.port is None or parts.port >= 0
        except ValueError:
            return "expected url"
        ok = bool(parts.scheme) and bool(parts.netloc) and port_ok and not any(c.isspace() for c in value)
        return None if ok else "expected url"
    return None


def check_env(contract: EnvContract, candidate: Mapping[str, str], ignore: Iterable[str] = ()) -> ContractReport:
    """Compare a runtime mapping with the contract.

    - ``missing``: a required key is absent or empty;
    - ``extra``: a candidate key is not documented (keys in ``ignore`` are skipped);
    - ``type``: a non-empty value does not satisfy the declared type.

    Values of sensitive keys are never shown; other values are shown as ``repr``.
    """
    ignored = frozenset(ignore)
    findings: list[Finding] = []

    for key, spec in contract.specs.items():
        if spec.required and not candidate.get(key, ""):
            findings.append(Finding("missing", key, "required key is missing or empty"))

    for key in candidate:
        if key not in contract.specs and key not in ignored:
            findings.append(Finding("extra", key, "key is not documented in .env.example"))

    for key, spec in contract.specs.items():
        if key not in candidate or candidate[key] == "":
            continue
        value = candidate[key]
        reason = _type_problem(spec, value)
        if reason is None:
            continue
        if spec.sensitive:
            shown = mask_value(value)
            message = f"{reason} (value masked)"
        else:
            shown = repr(value)
            message = f"{reason}, got {shown}"
        findings.append(Finding("type", key, message, shown))

    findings.sort(key=lambda f: (f.key, f.kind))
    return ContractReport(findings=tuple(findings))
