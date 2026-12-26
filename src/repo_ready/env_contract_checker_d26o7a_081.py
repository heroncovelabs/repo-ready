"""Deterministic check of a runtime environment against a ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` template and returns one
:class:`EnvSpec` per documented key. Supported syntax:

- blank lines and full-line comments (``# ...``) are ignored;
- an optional ``export`` prefix, unquoted, single-quoted and double-quoted
  values, and trailing ``# comments`` after a value;
- inline annotations in the trailing comment: ``# type: int|bool|url|secret``
  (default ``str``) and ``# optional`` (keys are required by default).

``check_contract(specs, candidate)`` compares a mapping of runtime values with
the parsed contract and reports missing required keys, extra undocumented keys
and type mismatches. A value is missing when it is absent or blank.

Masking: values of ``secret``-typed keys and of sensitive-named keys (names
containing ``secret``, ``password``, ``token``, ``apikey``, ``privatekey``,
``accesskey``, ``credential`` or ending in ``key``) never appear in any
diagnostic; they are shown as ``MASK``. Extra undocumented keys are reported by
name only. Output is sorted and deterministic, and only the Python standard
library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "ContractReport",
    "EnvExampleError",
    "EnvSpec",
    "TypeMismatch",
    "check_contract",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "***"
TYPES = frozenset({"str", "int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"^(?:export[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)[ \t]*=")
_INLINE_COMMENT_RE = re.compile(r"(?:^|\s)#")
_TYPE_RE = re.compile(r"\btype:\s*([^\s,]*)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_FRAGMENTS = ("secret", "password", "passwd", "token", "apikey", "privatekey", "accesskey", "credential")


class EnvExampleError(ValueError):
    """Raised when a ``.env.example`` file cannot be parsed. Messages never include values."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key. ``default`` is the template value and is never reported."""

    name: str
    type: str
    required: bool
    secret: bool
    default: str
    line: int


@dataclass(frozen=True)
class TypeMismatch:
    """A present value that does not match the declared type. ``display`` is already masked."""

    name: str
    expected: str
    display: str


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_contract`; every field is safe to print."""

    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    mismatches: tuple[TypeMismatch, ...] = ()

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.mismatches)

    def render(self) -> str:
        lines = [f"missing required key: {name}" for name in self.missing]
        lines += [f"undocumented key: {name}" for name in self.extra]
        lines += [f"type mismatch: {m.name} expected {m.expected}, got {m.display}" for m in self.mismatches]
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """True when a key name suggests its value is a credential."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS) or compact.endswith("key")


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse a ``.env.example`` document into specs keyed by name, in file order."""
    specs: dict[str, EnvSpec] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _KEY_RE.match(line)
        if match is None:
            raise EnvExampleError(f"line {lineno}: expected KEY=VALUE")
        name = match.group(1)
        if name in specs:
            raise EnvExampleError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(line[match.end():], lineno)
        type_name, optional = _annotations(comment, lineno)
        specs[name] = EnvSpec(
            name=name,
            type=type_name,
            required=not optional,
            secret=type_name == "secret" or is_sensitive_name(name),
            default=value,
            line=lineno,
        )
    return specs


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, trailing comment)."""
    rest = rest.lstrip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        i = 1
        while i < len(rest):
            char = rest[i]
            if quote == '"' and char == "\\" and i + 1 < len(rest) and rest[i + 1] in ('"', "\\"):
                chars.append(rest[i + 1])
                i += 2
                continue
            if char == quote:
                break
            chars.append(char)
            i += 1
        else:
            raise EnvExampleError(f"line {lineno}: unterminated quoted value")
        trailing = rest[i + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise EnvExampleError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), trailing[1:]
    match = _INLINE_COMMENT_RE.search(rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end():]


def _annotations(comment: str, lineno: int) -> tuple[str, bool]:
    """Return (type, optional) from a trailing comment."""
    type_name = "str"
    type_match = _TYPE_RE.search(comment)
    if type_match is not None:
        type_name = type_match.group(1).lower()
        if type_name not in TYPES:
            raise EnvExampleError(f"line {lineno}: unknown type annotation {type_match.group(1)!r}")
    return type_name, _OPTIONAL_RE.search(comment) is not None


def check_contract(specs: Mapping[str, EnvSpec], candidate: Mapping[str, str]) -> ContractReport:
    """Compare runtime values in ``candidate`` with the contract ``specs``."""
    missing: list[str] = []
    mismatches: list[TypeMismatch] = []
    for name in sorted(specs):
        spec = specs[name]
        value = candidate.get(name)
        if value is None or not value.strip():
            if spec.required:
                missing.append(name)
            continue
        if not _matches(spec.type, value.strip()):
            mismatches.append(TypeMismatch(name=name, expected=spec.type, display=_display(spec, value)))
    extra = sorted(name for name in candidate if name not in specs)
    return ContractReport(missing=tuple(missing), extra=tuple(extra), mismatches=tuple(mismatches))


def _matches(type_name: str, value: str) -> bool:
    if type_name == "int":
        return _INT_RE.match(value) is not None
    if type_name == "bool":
        return value.lower() in _BOOL_VALUES
    if type_name == "url":
        parts = urlsplit(value)
        return bool(parts.scheme) and bool(parts.netloc)
    return True  # str and secret: any non-blank value


def _display(spec: EnvSpec, value: str) -> str:
    if spec.secret:
        return MASK
    return repr(value)
