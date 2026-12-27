"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file and returns an
``EnvContract`` describing every documented key. Supported syntax:

- blank lines and full-line ``#`` comments;
- ``KEY=value``, ``KEY='value'`` and ``KEY="value"`` (quoted values may contain
  ``#`` and ``=``);
- an inline trailing comment carrying a type annotation, e.g.
  ``PORT=8080  # type: int``. Supported types are ``int``, ``bool``, ``url``
  and ``secret``.

A documented key with an empty value is *required*; a key with a non-empty
value is optional and that value is its default.

``check_env_contract(contract, candidate)`` compares a candidate mapping with
the contract and reports missing required keys, undocumented extra keys and
type mismatches. Results are sorted, so output is deterministic.

Secrets are never printed: keys annotated ``# type: secret`` and keys whose
names look sensitive (``PASSWORD``, ``TOKEN``, ``SECRET``, ``API_KEY``, ...)
have their values masked in every diagnostic produced here, including parse
errors, which report line numbers only. Only the Python standard library is
used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "EnvContract",
    "EnvContractError",
    "EnvContractReport",
    "EnvSpec",
    "TypeIssue",
    "check_env_contract",
    "format_report",
    "is_sensitive_key",
    "mask_value",
    "parse_env_example",
]

MASK = "********"
VALID_TYPES = frozenset({"int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_ANNOTATION_RE = re.compile(r"(?:^|\s)type:\s*([A-Za-z_]+)\b", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
# Compacted (lower-cased, alphanumeric-only) key-name fragments that mark a key as sensitive.
_SENSITIVE_FRAGMENTS = ("accesskey", "apikey", "credential", "passwd", "password", "privatekey", "secret", "token")
_DISPLAY_LIMIT = 64


class EnvContractError(ValueError):
    """Raised when a ``.env.example`` file cannot be parsed. Messages never echo raw values."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from ``.env.example``."""

    key: str
    default: str
    type: str | None = None
    line: int = 0

    @property
    def required(self) -> bool:
        return self.default == ""

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_key(self.key)


@dataclass(frozen=True)
class EnvContract:
    """All documented keys, keyed by name."""

    specs: Mapping[str, EnvSpec] = field(default_factory=dict)

    def __contains__(self, key: object) -> bool:
        return key in self.specs


@dataclass(frozen=True)
class TypeIssue:
    """A candidate value that does not satisfy its annotated type.

    ``shown`` is already masked for sensitive keys, so it is safe to print.
    """

    key: str
    expected: str
    shown: str


@dataclass(frozen=True)
class EnvContractReport:
    missing_required: tuple[str, ...] = ()
    extra_keys: tuple[str, ...] = ()
    type_errors: tuple[TypeIssue, ...] = ()

    @property
    def ok(self) -> bool:
        return not (self.missing_required or self.extra_keys or self.type_errors)


def is_sensitive_key(key: str) -> bool:
    """Return True when a key name suggests it holds a secret."""
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(key: str, value: str, *, sensitive: bool | None = None) -> str:
    """Return ``value`` for display, or ``MASK`` when the key is sensitive."""
    if sensitive is None:
        sensitive = is_sensitive_key(key)
    if sensitive:
        return MASK
    if len(value) > _DISPLAY_LIMIT:
        return value[:_DISPLAY_LIMIT] + "..."
    return value


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, trailing comment)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        i = 1
        chars: list[str] = []
        while i < len(raw):
            ch = raw[i]
            if ch == "\\" and i + 1 < len(raw) and raw[i + 1] == quote:
                chars.append(quote)
                i += 2
                continue
            if ch == quote:
                rest = raw[i + 1 :].strip()
                if rest and not rest.startswith("#"):
                    raise EnvContractError(f"line {lineno}: unexpected text after closing quote")
                return "".join(chars), rest
            chars.append(ch)
            i += 1
        raise EnvContractError(f"line {lineno}: unterminated quoted value")
    match = re.search(r"(?:^|\s)#", raw)
    if match:
        return raw[: match.start()].strip(), raw[match.start() :].strip()
    return raw, ""


def parse_env_example(text: str) -> EnvContract:
    """Parse ``.env.example`` text into an ``EnvContract``.

    Raises ``EnvContractError`` (naming the line number only) on malformed
    lines, invalid key names, unknown type annotations or duplicate keys.
    """
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            raise EnvContractError(f"line {lineno}: expected KEY=value")
        key, _, raw_value = stripped.partition("=")
        key = key.strip()
        if not _KEY_RE.match(key):
            raise EnvContractError(f"line {lineno}: invalid key name")
        if key in specs:
            raise EnvContractError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(raw_value, lineno)
        type_name: str | None = None
        annotation = _TYPE_ANNOTATION_RE.search(comment)
        if annotation:
            type_name = annotation.group(1).lower()
            if type_name not in VALID_TYPES:
                raise EnvContractError(f"line {lineno}: unknown type annotation")
        specs[key] = EnvSpec(key=key, default=value, type=type_name, line=lineno)
    return EnvContract(specs=dict(sorted(specs.items())))


def _type_problem(type_name: str, value: str) -> bool:
    """Return True when ``value`` violates ``type_name``."""
    if type_name == "int":
        return _INT_RE.match(value.strip()) is None
    if type_name == "bool":
        return value.strip().lower() not in _BOOL_VALUES
    if type_name == "url":
        parts = urlsplit(value.strip())
        return not (parts.scheme and parts.netloc)
    if type_name == "secret":
        return value == ""
    return False


def check_env_contract(contract: EnvContract, candidate: Mapping[str, str]) -> EnvContractReport:
    """Compare ``candidate`` with ``contract``.

    A required key counts as missing when absent or empty. Empty optional
    values are accepted without a type check.
    """
    missing: list[str] = []
    type_errors: list[TypeIssue] = []
    for key in sorted(contract.specs):
        spec = contract.specs[key]
        value = candidate.get(key)
        if value is None or value == "":
            if spec.required:
                missing.append(key)
            continue
        if spec.type and _type_problem(spec.type, value):
            type_errors.append(
                TypeIssue(key=key, expected=spec.type, shown=mask_value(key, value, sensitive=spec.sensitive))
            )
    extra = sorted(k for k in candidate if k not in contract.specs)
    return EnvContractReport(
        missing_required=tuple(missing),
        extra_keys=tuple(extra),
        type_errors=tuple(type_errors),
    )


def format_report(report: EnvContractReport) -> str:
    """Render a report as deterministic, secret-safe text."""
    if report.ok:
        return "env contract: OK"
    lines = ["env contract: FAILED"]
    for key in report.missing_required:
        lines.append(f"missing required: {key}")
    for key in report.extra_keys:
        lines.append(f"undocumented extra: {key}")
    for issue in report.type_errors:
        lines.append(f"type mismatch: {issue.key} expected {issue.expected}, got {issue.shown}")
    return "\n".join(lines)
