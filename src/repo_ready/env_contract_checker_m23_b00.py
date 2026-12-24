"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: nothing is read from disk or from the
process environment.  The caller passes the example text and the candidate
mapping.

Example syntax
--------------
- blank lines and lines starting with ``#`` are ignored;
- ``KEY=value``, optionally prefixed with ``export``;
- single-quoted values are literal; double-quoted values understand ``\\"`` and
  ``\\\\``; in unquoted values ``#`` starts a comment only after whitespace;
- an inline ``# type: int|bool|url|secret`` comment annotates the key.

Every documented key is required.  A key listed twice takes its last value and
type, and stays secret if any of its lines was annotated ``secret``.

Masking
-------
A value is replaced by :data:`MASK` when its key is annotated ``secret`` or has
a sensitive name, when it contains such a value of any key, or when it is a URL
carrying credentials.  Parse errors report line numbers, never line content.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPE_MISMATCH",
    "ContractReport",
    "Diagnostic",
    "EnvExampleError",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "********"

#: Diagnostic kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)

_TYPES = frozenset({"int", "bool", "url", "secret"})
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ASSIGNMENT = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_ANNOTATION = re.compile(r"#\s*type\s*:\s*([^\s#]*)")
_INTEGER = re.compile(r"[+-]?[0-9]+")
_SENSITIVE_NAME = re.compile(
    r"SECRET|TOKEN|PASS|PWD|KEY|CREDENTIAL|PRIVATE|AUTH"
    r"|COOKIE|SALT|SIGNATURE|CERT|DSN",
    re.IGNORECASE,
)


class EnvExampleError(ValueError):
    """A ``.env.example`` line cannot be parsed."""


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable.

    ``type`` is ``"int"``, ``"bool"``, ``"url"``, ``"secret"`` or ``None``.
    ``default`` is the example value; it is left out of ``repr``.
    """

    name: str
    type: str | None
    sensitive: bool
    line: int
    default: str = field(default="", repr=False)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation.  ``value`` is already masked where required."""

    kind: str
    key: str
    expected: str | None = None
    value: str | None = None

    @property
    def message(self) -> str:
        """Deterministic one-line summary."""
        if self.kind == MISSING_KEY:
            return f"missing required key {self.key!r}"
        if self.kind == EXTRA_KEY:
            return f"undocumented key {self.key!r} (value: {self.value!r})"
        return f"type mismatch for {self.key!r}: expected {self.expected}, got {self.value!r}"


@dataclass(frozen=True)
class ContractReport:
    """Diagnostics sorted by kind in :data:`KINDS` order, then by key."""

    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        """One ``kind: message`` line per diagnostic, or an OK line."""
        if self.ok:
            return "environment contract satisfied"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Whether a variable name suggests that its value is confidential."""
    return _SENSITIVE_NAME.search(name) is not None


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    text = raw.lstrip()
    if not text.startswith(('"', "'")):
        comment = re.search(r"\s#", raw)
        if comment is None:
            return raw.strip(), ""
        return raw[: comment.start()].strip(), raw[comment.start() :].strip()

    quote = text[0]
    chars: list[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if quote == '"' and char == "\\" and text[index + 1 : index + 2] in ('"', "\\"):
            chars.append(text[index + 1])
            index += 2
            continue
        if char == quote:
            rest = text[index + 1 :].strip()
            if rest and not rest.startswith("#"):
                raise EnvExampleError(f"line {line}: unexpected text after closing quote")
            return "".join(chars), rest
        chars.append(char)
        index += 1
    raise EnvExampleError(f"line {line}: unterminated quoted value")


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: When a line is not an assignment, a quoted value is
            malformed, or a type annotation is not one of the supported types.
    """
    if not isinstance(text, str):
        raise TypeError(f"example text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvVarSpec] = {}
    for number, raw_line in enumerate(text.removeprefix("\ufeff").split("\n"), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(f"line {number}: expected KEY=value")
        name = match.group(1)
        value, comment = _split_value(match.group(2), number)
        annotation = _ANNOTATION.search(comment)
        kind = annotation.group(1) if annotation else None
        if kind is not None and kind not in _TYPES:
            raise EnvExampleError(f"line {number}: unsupported type annotation")
        previous = specs.get(name)
        sensitive = (
            kind == "secret"
            or is_sensitive_name(name)
            or (previous is not None and previous.sensitive)
        )
        specs[name] = EnvVarSpec(name, kind, sensitive, number, value)
    return specs


def _matches_type(value: str, kind: str | None) -> bool:
    if kind == "int":
        return _INTEGER.fullmatch(value) is not None
    if kind == "bool":
        return value.lower() in _BOOLEANS
    if kind == "url":
        if any(char.isspace() for char in value):
            return False
        try:
            parts = urlsplit(value)
            parts.port  # raises ValueError for a malformed or out-of-range port
        except ValueError:
            return False
        return bool(parts.scheme and parts.hostname)
    return True


def _has_credentials(value: str) -> bool:
    """Whether ``value`` may be a URL with a user-info part.

    Any ``@`` after ``://`` counts, because an unencoded ``/``, ``?`` or ``#``
    in a password hides where the user-info ends.  This errs towards masking.
    """
    return "@" in value.partition("://")[2]


def check_env_contract(example: str, candidate: Mapping[str, str]) -> ContractReport:
    """Validate ``candidate`` against the ``.env.example`` text ``example``.

    Booleans are ``true/false``, ``1/0``, ``yes/no`` or ``on/off`` in any case;
    URLs need a scheme and a host; ``secret`` and unannotated keys accept any
    string.

    Raises:
        TypeError: When ``example`` is not a string, ``candidate`` is not a
            mapping, or one of its keys or values is not a string.
        EnvExampleError: When ``example`` cannot be parsed.
    """
    specs = parse_env_example(example)
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str):
            raise TypeError(f"candidate keys must be strings, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate value for {key!r} must be a string")

    def sensitive(key: str) -> bool:
        return specs[key].sensitive if key in specs else is_sensitive_name(key)

    secrets = {value for key, value in candidate.items() if sensitive(key)}
    secrets.update(spec.default for spec in specs.values() if spec.sensitive)
    secrets.discard("")

    def masked(key: str) -> str:
        value = candidate[key]
        if sensitive(key) or _has_credentials(value) or any(s in value for s in secrets):
            return MASK
        return value

    found = [Diagnostic(MISSING_KEY, key) for key in sorted(specs.keys() - candidate.keys())]
    found += [
        Diagnostic(EXTRA_KEY, key, value=masked(key))
        for key in sorted(candidate.keys() - specs.keys())
    ]
    found += [
        Diagnostic(TYPE_MISMATCH, key, specs[key].type, masked(key))
        for key in sorted(specs.keys() & candidate.keys())
        if not _matches_type(candidate[key], specs[key].type)
    ]
    return ContractReport(tuple(found))
