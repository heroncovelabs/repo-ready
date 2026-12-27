"""Check a runtime environment mapping against an ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file into ``EnvSpec``
records. Supported syntax:

- blank lines and full-line ``#`` comments are ignored;
- ``KEY=value``, optionally prefixed with ``export``;
- single- or double-quoted values (``#`` inside quotes is literal), followed
  by an optional trailing comment;
- inline comments on unquoted values (``KEY=value # note``);
- inline type annotations in a comment: ``# type: int|bool|url|secret``.

A key whose documented value is empty is *required*; a key with a value is
optional and that value is its documentation default.

``check_env_contract(example_text, candidate)`` compares a candidate mapping
(for example ``os.environ``) with the contract and returns a
``ContractReport`` listing missing required keys, undocumented extra keys and
type mismatches. ``render_report(report)`` turns the report into text.

Masking: values of ``secret``-annotated keys and of sensitive-named keys
(``*PASSWORD*``, ``*TOKEN*``, ``*SECRET*``, ...) are never echoed; ``url``
values are not echoed either because they may embed credentials. Extra keys
are reported by name only, and parse errors carry line numbers without line
content. Only the standard library is used and output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "REDACTED",
    "ContractReport",
    "EnvContractError",
    "EnvSpec",
    "TypeMismatch",
    "check_env_contract",
    "is_sensitive_key",
    "mask_value",
    "parse_env_example",
    "render_report",
]

REDACTED = "[REDACTED]"

ANNOTATION_TYPES = frozenset({"int", "bool", "url", "secret"})

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as sensitive.
_SENSITIVE_NAME_FRAGMENTS = (
    "accesskey",
    "apikey",
    "auth",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

_KEY_LINE = re.compile(r"^(?:export\s+)?(?P<key>[A-Za-z_][A-Za-z0-9_.-]*)\s*=(?P<rest>.*)$")
_INLINE_COMMENT = re.compile(r"(?<=\s)#")
_TYPE_ANNOTATION = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s/?#]+\S*")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvContractError(ValueError):
    """Raised for a malformed ``.env.example`` file. Messages never echo values."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from an ``.env.example`` file."""

    key: str
    default: str
    type: str | None
    line: int

    @property
    def required(self) -> bool:
        return self.default == ""

    @property
    def sensitive(self) -> bool:
        return self.type in ("secret", "url") or is_sensitive_key(self.key)


@dataclass(frozen=True)
class TypeMismatch:
    key: str
    expected: str
    value: str  # already masked; safe to print


@dataclass(frozen=True)
class ContractReport:
    missing: tuple[str, ...]
    extra: tuple[str, ...]
    type_errors: tuple[TypeMismatch, ...]

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.type_errors)


def is_sensitive_key(key: str) -> bool:
    """Return True when a key name looks like it holds a secret."""
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SENSITIVE_NAME_FRAGMENTS)


def mask_value(key: str, value: str, expected: str | None = None) -> str:
    """Return the value to show in diagnostics, masking sensitive ones."""
    if expected in ("secret", "url") or is_sensitive_key(key):
        return REDACTED
    return f"'{value}'"


def _split_unquoted(rest: str) -> tuple[str, str]:
    match = _INLINE_COMMENT.search(rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.start() :].strip()


def _split_quoted(rest: str, line_no: int) -> tuple[str, str]:
    quote = rest[0]
    chars: list[str] = []
    i = 1
    while i < len(rest):
        ch = rest[i]
        if quote == '"' and ch == "\\" and i + 1 < len(rest) and rest[i + 1] in '"\\':
            chars.append(rest[i + 1])
            i += 2
            continue
        if ch == quote:
            tail = rest[i + 1 :].strip()
            if tail and not tail.startswith("#"):
                raise EnvContractError(f"line {line_no}: unexpected text after closing quote")
            return "".join(chars), tail
        chars.append(ch)
        i += 1
    raise EnvContractError(f"line {line_no}: unterminated quoted value")


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into a mapping of key to ``EnvSpec``."""
    specs: dict[str, EnvSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _KEY_LINE.match(stripped)
        if match is None:
            raise EnvContractError(f"line {line_no}: not a KEY=value line")
        key = match.group("key")
        rest = match.group("rest")
        if rest.lstrip()[:1] in ("'", '"'):
            rest = rest.lstrip()
            value, comment = _split_quoted(rest, line_no)
        else:
            value, comment = _split_unquoted(rest)
        type_name: str | None = None
        if comment:
            annotation = _TYPE_ANNOTATION.search(comment)
            if annotation is not None:
                type_name = annotation.group(1).lower()
                if type_name not in ANNOTATION_TYPES:
                    raise EnvContractError(f"line {line_no}: unknown type annotation {type_name!r}")
        if key in specs:
            raise EnvContractError(f"line {line_no}: duplicate key {key}")
        specs[key] = EnvSpec(key=key, default=value, type=type_name, line=line_no)
    return specs


def _conforms(value: str, expected: str) -> bool:
    if expected == "int":
        return _INT.fullmatch(value) is not None
    if expected == "bool":
        return value.lower() in _BOOL_WORDS
    if expected == "url":
        return _URL.fullmatch(value) is not None
    return True  # "secret" accepts any non-empty value


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare a runtime mapping with the ``.env.example`` contract."""
    specs = parse_env_example(example_text)
    missing: list[str] = []
    type_errors: list[TypeMismatch] = []
    for key in sorted(specs):
        spec = specs[key]
        value = candidate.get(key)
        if value is None or value == "":
            if spec.required:
                missing.append(key)
            continue
        if spec.type is not None and not _conforms(value, spec.type):
            type_errors.append(TypeMismatch(key, spec.type, mask_value(key, value, spec.type)))
    extra = sorted(key for key in candidate if key not in specs)
    return ContractReport(tuple(missing), tuple(extra), tuple(type_errors))


def render_report(report: ContractReport) -> str:
    """Render a report as deterministic text that never contains raw secret values."""
    if report.ok:
        return "env contract: OK"
    lines = ["env contract: FAILED"]
    lines += [f"missing required key: {key}" for key in report.missing]
    lines += [f"undocumented key: {key}" for key in report.extra]
    lines += [f"type mismatch: {err.key} expected {err.expected}, got {err.value}" for err in report.type_errors]
    return "\n".join(lines)
