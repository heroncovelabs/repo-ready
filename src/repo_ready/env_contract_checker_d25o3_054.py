"""Deterministic contract check of a runtime environment against ``.env.example``.

:func:`parse_env_example` reads dotenv-style text and
:func:`check_env_contract` validates a candidate mapping against it.  Nothing is
read from disk or from ``os.environ``; callers pass both inputs in.

Template syntax
---------------
- blank lines and lines starting with ``#`` are ignored;
- ``KEY=value``, optionally prefixed with ``export``;
- values may be unquoted, ``'single'`` quoted (literal) or ``"double"`` quoted
  (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` are unescaped).  A ``#`` inside quotes is
  part of the value; in an unquoted value it starts a comment only when preceded
  by whitespace;
- an inline ``# type: int|bool|url|secret`` comment annotates the key.

Every documented key is required.  When a key is repeated the last declaration
wins, except that a ``secret`` annotation on any of them keeps the key masked.

Masking
-------
Diagnostics never contain the value of a key that is annotated ``secret`` or
has a sensitive name (:func:`is_sensitive_name`).  Another key's value is also
masked when it contains such a value or looks like it carries credentials.
Missing and extra keys are reported by name only.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "EnvContractReport",
    "EnvExampleParseError",
    "EnvVarSpec",
    "TypeMismatch",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Fixed replacement for hidden values; it does not reveal their length.
MASK = "********"
#: Supported type annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_DOUBLE_QUOTED_RE = re.compile(r'^"((?:[^"\\]|\\.)*)"(.*)$')
_SINGLE_QUOTED_RE = re.compile(r"^'([^']*)'(.*)$")
_COMMENT_START_RE = re.compile(r"\s#")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*([^\s#]*)")
_ESCAPE_RE = re.compile(r'\\(["\\nt])')
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = (
    "SECRET",
    "TOKEN",
    "PASS",  # also PASSWORD, PASSWD and PASSPHRASE
    "PWD",
    "KEY",
    "CREDENTIAL",
    "AUTH",
    "PRIVATE",
    "DSN",
    "DATABASE_URL",
    "CONNECTION",
    "COOKIE",
    "SESSION",
    "SALT",
    "CERT",
    "SIGNATURE",
)
#: Characters that suggest a value embeds userinfo or query credentials.
_CREDENTIAL_MARKERS = ("@", "?", "=")


class EnvExampleParseError(ValueError):
    """A template line cannot be parsed.  The message never quotes the line."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line


@dataclass(frozen=True)
class EnvVarSpec:
    """One key documented in the template.

    ``type`` is one of :data:`TYPES` or ``None``.  ``value`` is the template
    value; it is left out of ``repr`` so it cannot leak into logs.
    """

    name: str
    type: str | None
    line: int
    value: str = field(repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class TypeMismatch:
    """A candidate value that does not match its annotation.

    ``shown`` is the display form of the value: :data:`MASK` or its ``repr``.
    """

    name: str
    expected: str
    shown: str

    @property
    def message(self) -> str:
        return f"type mismatch: {self.name} expected {self.expected}, got {self.shown}"


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`check_env_contract`; every tuple is sorted by key name."""

    missing: tuple[str, ...]
    extra: tuple[str, ...]
    mismatches: tuple[TypeMismatch, ...]

    @property
    def ok(self) -> bool:
        """``True`` when there are no missing, extra or mistyped keys."""
        return not (self.missing or self.extra or self.mismatches)

    def format(self) -> str:
        """Return one line per problem (missing, extra, mismatches), or an OK line."""
        if self.ok:
            return "environment matches contract"
        lines = [f"missing required key: {name}" for name in self.missing]
        lines += [f"undocumented key: {name}" for name in self.extra]
        lines += [mismatch.message for mismatch in self.mismatches]
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, **asdict(self)}


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` suggests a secret (case-insensitive substring match)."""
    upper = name.upper()
    return any(part in upper for part in _SENSITIVE_PARTS)


def _split_value(rest: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    body = rest.lstrip()
    if body.startswith(('"', "'")):
        double = body.startswith('"')
        match = (_DOUBLE_QUOTED_RE if double else _SINGLE_QUOTED_RE).match(body)
        if match is None:
            raise EnvExampleParseError(line, "unterminated quoted value")
        value, tail = match.group(1), match.group(2).strip()
        if tail and not tail.startswith("#"):
            raise EnvExampleParseError(line, "unexpected text after quoted value")
        if double:
            value = _ESCAPE_RE.sub(lambda found: _ESCAPES[found.group(1)], value)
        return value, tail
    # Searched in ``rest`` so that ``KEY= # note`` is an empty value.
    comment = _COMMENT_START_RE.search(rest)
    if comment is None:
        return rest.strip(), ""
    return rest[: comment.start()].strip(), rest[comment.start() :].strip()


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleParseError: For a line that is not ``KEY=value``, a badly
            quoted value or an unsupported type annotation.
    """
    if not isinstance(text, str):
        raise TypeError(f"template text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvVarSpec] = {}
    for number, raw in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if match is None:
            raise EnvExampleParseError(number, "expected KEY=value")
        name = match.group(1)
        value, comment = _split_value(match.group(2), number)
        annotation = _ANNOTATION_RE.search(comment)
        kind = annotation.group(1) if annotation else None
        if kind is not None and kind not in TYPES:
            raise EnvExampleParseError(number, f"type annotation must be one of {'|'.join(TYPES)}")
        previous = specs.get(name)
        if previous is not None and previous.type == "secret":
            kind = "secret"
        specs[name] = EnvVarSpec(name, kind, number, value)
    return specs


def _matches(kind: str, value: str) -> bool:
    if kind == "int":
        return _INT_RE.fullmatch(value) is not None
    if kind == "bool":
        return value.lower() in _BOOL_VALUES
    if kind == "url":
        if any(char.isspace() for char in value):
            return False
        try:
            parts = urlsplit(value)
            parts.port  # noqa: B018 - raises ValueError for an invalid port
        except ValueError:
            return False
        if parts.scheme == "file":
            return bool(parts.path)
        return bool(parts.scheme and parts.hostname)
    # ``secret`` accepts any string.
    return True


def _display(spec: EnvVarSpec, value: str, hidden: set[str]) -> str:
    if (
        spec.sensitive
        or any(marker in value for marker in _CREDENTIAL_MARKERS)
        or any(secret in value for secret in hidden)
    ):
        return MASK
    return repr(value)


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvContractReport:
    """Validate ``candidate`` against the contract in ``example_text``.

    Args:
        example_text: Contents of a ``.env.example`` file.
        candidate: Runtime environment as a mapping of names to string values.

    Raises:
        TypeError: When ``example_text`` is not a string, ``candidate`` is not a
            mapping, or one of its keys or values is not a string.
        EnvExampleParseError: When the template cannot be parsed.
    """
    specs = parse_env_example(example_text)
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"candidate keys must be strings, got {type(name).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate value for {name!r} must be a string, got {type(value).__name__}")

    hidden = {spec.value for spec in specs.values() if spec.sensitive}
    hidden |= {
        value
        for name, value in candidate.items()
        if is_sensitive_name(name) or (name in specs and specs[name].sensitive)
    }
    hidden.discard("")

    mismatches: list[TypeMismatch] = []
    for name in sorted(specs.keys() & candidate.keys()):
        spec = specs[name]
        value = candidate[name]
        if spec.type is not None and not _matches(spec.type, value):
            mismatches.append(TypeMismatch(name, spec.type, _display(spec, value, hidden)))

    return EnvContractReport(
        missing=tuple(sorted(specs.keys() - candidate.keys())),
        extra=tuple(sorted(candidate.keys() - specs.keys())),
        mismatches=tuple(mismatches),
    )
