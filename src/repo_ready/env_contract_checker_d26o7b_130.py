"""Check a runtime environment mapping against an ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file into ``EnvSpec``
entries. Supported syntax:

- full-line comments (``# ...``) and blank lines are ignored;
- an optional ``export `` prefix;
- unquoted, single-quoted and double-quoted values (quotes are stripped);
- inline comments after a value (``KEY=1 # note``);
- inline type annotations ``# type: int|bool|url|secret`` (also ``str``).

A key whose example value is empty is *required*; a key with a non-empty
example value is optional and that value is its default.

``validate_env(spec, candidate)`` compares a candidate mapping with the spec
and reports missing required keys, extra undocumented keys and type
mismatches. Results are sorted and deterministic.

Secret-annotated keys and keys whose names look sensitive (password, token,
secret, ...) are masked: every diagnostic shows ``MASK`` in place of their
value, so raw values never appear in findings or in ``format_report`` output.
Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "ContractError",
    "EnvSpec",
    "Finding",
    "format_report",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "validate_env",
]

MASK = "********"

VALID_TYPES = frozenset({"str", "int", "bool", "url", "secret"})

_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INT = re.compile(r"^[+-]?\d+$")
_TYPE_ANNOTATION = re.compile(r"(?:^|\s)type:\s*([A-Za-z]+)\b", re.IGNORECASE)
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
_SENSITIVE_WORDS = frozenset({"key", "pass", "pwd", "secret", "token", "credential", "credentials"})


class ContractError(ValueError):
    """Raised when an ``.env.example`` file is malformed. Messages never include values."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented variable from an ``.env.example`` file."""

    name: str
    default: str
    type: str  # one of VALID_TYPES
    line: int

    @property
    def required(self) -> bool:
        return self.default == ""

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)

    def __repr__(self) -> str:  # keep example defaults out of reprs and tracebacks
        default = MASK if self.sensitive and self.default else self.default
        return f"EnvSpec(name={self.name!r}, default={default!r}, type={self.type!r}, line={self.line})"


@dataclass(frozen=True)
class Finding:
    """One contract violation. ``display`` is already masked and safe to print."""

    kind: str  # "missing" | "extra" | "type"
    key: str
    message: str
    display: str | None = None


def is_sensitive_name(name: str) -> bool:
    """Return True when a variable name looks like it holds a secret.

    Matches either a compound fragment (``APIKEY``, ``clientSecret``) or a
    whole word split on ``_``, ``-`` or ``.`` (``SIGNING_KEY``, ``DB_PWD``).
    """
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    if any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS):
        return True
    words = re.split(r"[_\-.]+", name.lower())
    return any(word in _SENSITIVE_WORDS for word in words)


def mask_value(name: str, value: str, spec_type: str | None = None) -> str:
    """Return the value to show in diagnostics: ``MASK`` if sensitive, else the value."""
    if spec_type == "secret" or is_sensitive_name(name):
        return MASK
    return value


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, comment) honouring quotes."""
    text = raw.lstrip()
    if text[:1] in ("'", '"'):
        quote = text[0]
        end = text.find(quote, 1)
        if end == -1:
            raise ContractError(f"line {lineno}: unterminated quoted value")
        value = text[1:end]
        rest = text[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ContractError(f"line {lineno}: unexpected text after quoted value")
        return value, rest[1:] if rest else ""
    hash_at = -1
    for index, char in enumerate(text):
        if char == "#" and (index == 0 or text[index - 1].isspace()):
            hash_at = index
            break
    if hash_at == -1:
        return text.strip(), ""
    return text[:hash_at].strip(), text[hash_at + 1 :]


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into a mapping of variable name to ``EnvSpec``.

    Raises ``ContractError`` for malformed lines, unknown type annotations or
    duplicate keys. Messages report line numbers and key names only.
    """
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        name, sep, rest = stripped.partition("=")
        name = name.strip()
        if not sep or not _KEY.match(name):
            raise ContractError(f"line {lineno}: expected KEY=value")
        if name in specs:
            raise ContractError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(rest, lineno)
        spec_type = "str"
        annotation = _TYPE_ANNOTATION.search(comment)
        if annotation:
            spec_type = annotation.group(1).lower()
            if spec_type not in VALID_TYPES:
                raise ContractError(f"line {lineno}: unknown type annotation for {name}")
        specs[name] = EnvSpec(name=name, default=value, type=spec_type, line=lineno)
    return specs


def _type_error(spec_type: str, value: str) -> str | None:
    """Return a description of why ``value`` fails ``spec_type``, or None if it is valid."""
    if spec_type == "int":
        return None if _INT.match(value) else "expected an integer"
    if spec_type == "bool":
        return None if value.lower() in _BOOL_VALUES else "expected a boolean (true/false/1/0/yes/no/on/off)"
    if spec_type == "url":
        parts = urlsplit(value)
        if parts.scheme and re.match(r"^[A-Za-z][A-Za-z0-9+.-]*$", parts.scheme) and parts.netloc:
            return None
        return "expected a URL with a scheme and host"
    if spec_type == "secret":
        return None if value != "" else "expected a non-empty secret"
    return None


def validate_env(spec: Mapping[str, EnvSpec], candidate: Mapping[str, str]) -> list[Finding]:
    """Compare ``candidate`` with ``spec`` and return findings sorted by key then kind.

    - ``missing``: a required key is absent or empty in ``candidate``;
    - ``extra``: ``candidate`` defines a key that the contract does not document;
    - ``type``: a documented key's value does not match its annotated type.

    Values of sensitive keys are masked in every finding.
    """
    findings: list[Finding] = []
    for name in sorted(spec):
        entry = spec[name]
        if name not in candidate or candidate[name] == "":
            if entry.required:
                findings.append(Finding("missing", name, f"required key {name} is missing"))
            continue
        value = str(candidate[name])
        problem = _type_error(entry.type, value)
        if problem is not None:
            shown = mask_value(name, value, entry.type)
            findings.append(
                Finding("type", name, f"{name} has type {entry.type}: {problem}; got {shown}", shown)
            )
    for name in sorted(candidate):
        if name not in spec:
            shown = mask_value(name, str(candidate[name]))
            findings.append(Finding("extra", name, f"undocumented key {name} (value {shown})", shown))
    return sorted(findings, key=lambda f: (f.key, f.kind))


def format_report(findings: list[Finding]) -> str:
    """Render findings as deterministic text. Only masked values can appear."""
    if not findings:
        return "env contract: OK"
    lines = [f"env contract: {len(findings)} problem(s)"]
    lines.extend(f"- [{finding.kind}] {finding.message}" for finding in findings)
    return "\n".join(lines)
