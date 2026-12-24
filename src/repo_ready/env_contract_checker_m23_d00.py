"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and fully deterministic.  :func:`parse_env_example`
reads a template and returns its declarations; :func:`validate_env_contract`
compares a candidate mapping with the template and returns a
:class:`ValidationReport` listing missing required keys, extra undocumented
keys and type mismatches.

The template
------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted;
an unquoted value ends at a `` #`` inline comment.  An inline comment of the
form ``# type: int|bool|url|secret`` declares the type of the variable; without
one the type is ``string``.  Every declared key is required.  Duplicate keys,
malformed lines, unknown type annotations and unterminated quotes raise
:class:`ValueError` and name the template line only, never its content.

Types
-----
- ``string``: any value;
- ``int``: an optionally signed decimal integer;
- ``bool``: ``true/false``, ``1/0``, ``yes/no`` or ``on/off``, any case;
- ``url``: an absolute URL with a scheme and a host and no whitespace;
- ``secret``: any non-empty value, always masked in diagnostics.

Masking
-------
A variable is sensitive when its type is ``secret`` or its name contains a
sensitive token (``SECRET``, ``PASSWORD``, ``TOKEN``, ``KEY``, ``CREDENTIAL``,
``PRIVATE``, ``AUTH`` and similar).  Every diagnostic shows a sensitive value
as :data:`MASK`; raw values of sensitive variables never appear in a report.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "EnvVar",
    "TypeMismatch",
    "ValidationReport",
    "format_report",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "validate_env_contract",
]

#: Supported variable types, as written in ``# type:`` annotations.
TYPES = ("string", "int", "bool", "url", "secret")

#: Placeholder shown in place of any sensitive value.
MASK = "***"

_KEY_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_NOTE_RE = re.compile(r"^type:\s*(\S+)$", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PREFIXES = ("SECRET", "PASSWORD", "PASSWD", "TOKEN", "CREDENTIAL", "PRIVATE")
_SENSITIVE_TOKENS = frozenset({"KEY", "APIKEY", "PASS", "AUTH"})


@dataclass(frozen=True)
class EnvVar:
    """One declared variable of a ``.env.example`` template."""

    name: str
    value: str
    type: str
    line: int

    @property
    def secret(self) -> bool:
        """Whether the value must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class TypeMismatch:
    """A candidate value that does not satisfy its declared type.

    ``display`` is the masked form of the value, safe to print.
    """

    name: str
    expected: str
    display: str


@dataclass(frozen=True)
class ValidationReport:
    """Result of :func:`validate_env_contract`, in template order."""

    missing: tuple[str, ...]
    extra: tuple[str, ...]
    type_errors: tuple[TypeMismatch, ...]

    @property
    def ok(self) -> bool:
        """``True`` when there are no missing, extra or mistyped variables."""
        return not (self.missing or self.extra or self.type_errors)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when a variable name looks like it holds a secret."""
    for token in name.upper().split("_"):
        if token in _SENSITIVE_TOKENS or token.startswith(_SENSITIVE_PREFIXES):
            return True
    return False


def mask_value(name: str, value: str, var_type: str = "string") -> str:
    """Return ``value`` unless the variable is sensitive, then :data:`MASK`."""
    if var_type == "secret" or is_sensitive_name(name):
        return MASK
    return value


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated quoted value")
        value = raw[1:end]
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, rest[1:].strip()
    if raw.startswith("#"):
        return "", raw[1:].strip()
    match = re.search(r"\s#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.end() :].strip()


def _annotation(comment: str, lineno: int) -> str | None:
    """Return the declared type from an inline comment, if it has one."""
    match = _TYPE_NOTE_RE.match(comment)
    if match is None:
        return None
    declared = match.group(1).lower()
    if declared not in TYPES:
        raise ValueError(f"line {lineno}: unknown type annotation")
    return declared


def parse_env_example(text: str) -> dict[str, EnvVar]:
    """Parse ``.env.example`` text into declarations keyed by name, in order.

    Raises :class:`TypeError` for a non-string ``text`` and :class:`ValueError`
    for malformed lines, duplicate keys, unknown type annotations or
    unterminated quotes.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    variables: dict[str, EnvVar] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _KEY_RE.match(stripped)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        name = match.group(1)
        if name in variables:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(match.group(2), lineno)
        var_type = _annotation(comment, lineno) or "string"
        variables[name] = EnvVar(name=name, value=value, type=var_type, line=lineno)
    return variables


def _matches(var_type: str, value: str) -> bool:
    """Return ``True`` when a non-empty ``value`` satisfies ``var_type``."""
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOL_VALUES
    if var_type == "url":
        if any(ch.isspace() for ch in value):
            return False
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def validate_env_contract(
    template: str, candidate: Mapping[str, str]
) -> ValidationReport:
    """Compare a candidate environment mapping with a ``.env.example`` template.

    A required key is missing when it is absent from ``candidate`` or empty.
    Keys in ``candidate`` that the template does not declare are extra.
    Raises :class:`TypeError` for non-string keys or values, and propagates the
    :class:`ValueError` raised by :func:`parse_env_example`.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be str")
    declared = parse_env_example(template)

    missing: list[str] = []
    type_errors: list[TypeMismatch] = []
    for name, var in declared.items():
        value = candidate.get(name, "")
        if value == "":
            missing.append(name)
        elif not _matches(var.type, value):
            display = mask_value(name, value, var.type)
            type_errors.append(TypeMismatch(name, var.type, display))
    extra = tuple(sorted(key for key in candidate if key not in declared))
    return ValidationReport(
        missing=tuple(missing), extra=extra, type_errors=tuple(type_errors)
    )


def format_report(report: ValidationReport) -> str:
    """Render a report as text lines.  Values are masked, never raw."""
    lines: list[str] = []
    for name in report.missing:
        lines.append(f"missing required: {name}")
    for name in report.extra:
        lines.append(f"extra undocumented: {name}")
    for item in report.type_errors:
        lines.append(
            f"type mismatch: {item.name} expected {item.expected}, got '{item.display}'"
        )
    return "\n".join(lines)
