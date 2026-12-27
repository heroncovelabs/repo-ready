"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example(text)`` reads ``.env.example`` text and returns an ordered
mapping of key -> :class:`EnvEntry`. Supported syntax per line:

- blank lines and full-line ``#`` comments are ignored;
- ``KEY=value``, optionally prefixed with ``export``;
- ``"double quoted"`` values (with backslash escapes) and ``'single quoted'``
  values, where ``#`` is literal;
- bare values, where a ``#`` preceded by whitespace starts an inline comment;
- inline type annotations in that comment: ``# type: int|bool|url|secret``.
  Keys without an annotation are plain strings.

A key is *required* when its example value is empty and *optional* otherwise.
A key is *secret* when annotated ``type: secret`` or when its name contains a
sensitive fragment (``password``, ``secret``, ``token``, ``api_key``, ...).

``validate_env(spec, candidate)`` compares a candidate mapping (for example the
runtime environment) with the spec and reports missing required keys, extra
undocumented keys and type mismatches. ``check_env_contract`` combines both.

Diagnostics never contain candidate values: type mismatches name the key and
the expected type only, so secret, sensitive and URL-credential values can
never leak. Reports store key names and type names only. Only the standard
library is used and results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "TYPES",
    "EnvContractError",
    "EnvContractReport",
    "EnvEntry",
    "TypeFinding",
    "check_env_contract",
    "parse_env_example",
    "validate_env",
]

TYPES = frozenset({"str", "int", "bool", "url", "secret"})

# Lower-cased, alphanumeric-only key fragments that mark a key as sensitive.
_SENSITIVE_FRAGMENTS = ("accesskey", "apikey", "credential", "passwd", "password", "privatekey", "secret", "token")

_KEY_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_.-]*)\s*=(.*)$")
_TYPE_ANNOTATION_RE = re.compile(r"(?:^|\s)type\s*:\s*([A-Za-z]+)\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")


class EnvContractError(ValueError):
    """Raised for malformed ``.env.example`` content. Messages never echo values."""


@dataclass(frozen=True)
class EnvEntry:
    """One documented key from ``.env.example``. ``line`` is 1-based."""

    key: str
    line: int
    value_type: str
    required: bool
    secret: bool


@dataclass(frozen=True)
class TypeFinding:
    """A candidate value that does not match its documented type."""

    key: str
    expected: str

    def message(self) -> str:
        return f"type mismatch: {self.key} expected {self.expected}, value is not a valid {self.expected}"


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`validate_env`. Holds key names and expected type names only."""

    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    type_errors: tuple[TypeFinding, ...] = ()

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.type_errors)

    def diagnostics(self) -> list[str]:
        lines = [f"missing required key: {key}" for key in self.missing]
        lines += [f"extra undocumented key: {key}" for key in self.extra]
        lines += [finding.message() for finding in self.type_errors]
        return lines


def _is_sensitive_name(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def _split_comment(rest: str) -> tuple[str, str | None]:
    """Split a bare value from its inline comment (``#`` after whitespace or at start)."""
    for index, char in enumerate(rest):
        if char == "#" and (index == 0 or rest[index - 1].isspace()):
            return rest[:index].strip(), rest[index + 1 :]
    return rest.strip(), None


def _parse_value(raw: str, line_no: int) -> tuple[str, str | None]:
    """Return ``(value, comment)`` for the text after ``=``."""
    text = raw.strip()
    if text[:1] not in ("'", '"'):
        return _split_comment(text)

    quote = text[0]
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if quote == '"' and char == "\\" and index + 1 < len(text):
            chars.append(text[index + 1])
            index += 2
            continue
        if char == quote:
            tail = text[index + 1 :].strip()
            if tail and not tail.startswith("#"):
                raise EnvContractError(f"line {line_no}: unexpected text after quoted value")
            return "".join(chars), (tail[1:] if tail else None)
        chars.append(char)
        index += 1
    raise EnvContractError(f"line {line_no}: unterminated quoted value")


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into ``{key: EnvEntry}`` in file order."""
    spec: dict[str, EnvEntry] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _KEY_RE.match(stripped)
        if match is None:
            raise EnvContractError(f"line {line_no}: expected KEY=value")
        key, raw_value = match.group(1), match.group(2)
        if key in spec:
            raise EnvContractError(f"line {line_no}: duplicate key {key}")

        value, comment = _parse_value(raw_value, line_no)
        value_type = "str"
        if comment is not None:
            annotation = _TYPE_ANNOTATION_RE.search(comment)
            if annotation is not None:
                value_type = annotation.group(1).lower()
                if value_type not in TYPES:
                    raise EnvContractError(f"line {line_no}: unknown type annotation {annotation.group(1)!r}")

        spec[key] = EnvEntry(
            key=key,
            line=line_no,
            value_type=value_type,
            required=value == "",
            secret=value_type == "secret" or _is_sensitive_name(key),
        )
    return spec


def _type_ok(value_type: str, value: str) -> bool:
    if value_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if value_type == "bool":
        return value.lower() in _BOOL_VALUES
    if value_type == "url":
        if any(char.isspace() for char in value) or "://" not in value:
            return False
        scheme, _, rest = value.partition("://")
        return _URL_SCHEME_RE.fullmatch(scheme) is not None and rest.split("/", 1)[0] != ""
    return True  # str and secret: any non-empty value


def validate_env(spec: Mapping[str, EnvEntry], candidate: Mapping[str, str]) -> EnvContractReport:
    """Compare ``candidate`` with ``spec``; output is sorted and deterministic."""
    missing: list[str] = []
    type_errors: list[TypeFinding] = []
    for key, entry in spec.items():
        value = candidate.get(key)
        if value is None or value == "":
            if entry.required:
                missing.append(key)
            continue
        if not _type_ok(entry.value_type, value):
            type_errors.append(TypeFinding(key=key, expected=entry.value_type))

    extra = sorted(key for key in candidate if key not in spec)
    return EnvContractReport(
        missing=tuple(sorted(missing)),
        extra=tuple(extra),
        type_errors=tuple(sorted(type_errors, key=lambda finding: finding.key)),
    )


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvContractReport:
    """Parse ``example_text`` and validate ``candidate`` against it."""
    return validate_env(parse_env_example(example_text), candidate)
