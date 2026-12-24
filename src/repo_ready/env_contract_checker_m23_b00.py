"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
template text and :func:`check_env_contract` compares a candidate mapping (for
example ``os.environ``, passed in by the caller) with it.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted (``\\"`` and ``\\\\`` are unescaped inside double quotes); an
unquoted value ends at a whitespace-preceded ``#``.  An inline comment may
annotate the type: ``# type: int``, ``bool``, ``url`` or ``secret``.  When a key
is defined more than once the last definition wins, but a key that was ever
annotated ``secret`` stays masked.  A malformed line or unknown type raises
:class:`EnvExampleError`, which never quotes the line.

The check
---------
Every documented key is required.  Findings are ``missing`` (documented but not
in the candidate), ``extra`` (in the candidate but undocumented) and
``type_mismatch``, sorted by kind in :data:`KINDS` order and then by key.
``int`` is an optionally signed run of ASCII digits, ``bool`` is one of
``true/false/1/0/yes/no/on/off`` (any case) and ``url`` needs a scheme and a
host.  ``secret`` and unannotated keys accept any string.

Masking
-------
Only type mismatches show a value.  It is replaced by :data:`MASK` when the key
is annotated ``secret`` or has a sensitive name, or when the value contains the
value of any such key.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractReport",
    "EnvDiagnostic",
    "EnvExampleEntry",
    "EnvExampleError",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Supported type annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)

#: Replacement for a hidden value; its length is independent of the value.
MASK = "********"

_SENSITIVE_PARTS = (
    "SECRET",
    "TOKEN",
    "PASS",
    "PWD",
    "KEY",
    "CREDENTIAL",
    "AUTH",
    "PRIVATE",
    "DSN",
    "DATABASE_URL",
    "CONNECTION_STRING",
    "COOKIE",
    "SALT",
    "CERT",
    "SIGNATURE",
)
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_DOUBLE_QUOTED_RE = re.compile(r'"((?:\\.|[^"\\])*)"(.*)')
_SINGLE_QUOTED_RE = re.compile(r"'([^']*)'(.*)")
_COMMENT_RE = re.compile(r"\s#")
_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([^\s#,;]*)", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvExampleError(ValueError):
    """A ``.env.example`` line cannot be parsed."""


@dataclass(frozen=True)
class EnvExampleEntry:
    """One documented variable; ``value`` is left out of ``repr``."""

    key: str
    value: str = field(repr=False)
    type: str | None
    line: int
    secret: bool


@dataclass(frozen=True)
class EnvDiagnostic:
    """One finding; ``value`` is already masked, or ``None`` when not shown."""

    kind: str
    key: str
    expected_type: str | None
    value: str | None
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`check_env_contract`."""

    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.diagnostics

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form of the report."""
        return {"ok": self.ok, "diagnostics": [asdict(item) for item in self.diagnostics]}

    def format(self) -> str:
        """Return one ``kind: message`` line per finding, or an OK line."""
        if self.ok:
            return "environment contract OK"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.diagnostics)


def is_sensitive_name(key: str) -> bool:
    """Return ``True`` when ``key`` looks like it names a secret."""
    upper = key.upper()
    return any(part in upper for part in _SENSITIVE_PARTS)


def _split_value(raw: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    body = raw.lstrip()
    if body.startswith(('"', "'")):
        pattern = _DOUBLE_QUOTED_RE if body[0] == '"' else _SINGLE_QUOTED_RE
        match = pattern.fullmatch(body)
        if match is None:
            raise EnvExampleError(f"line {number}: unterminated quoted value")
        value, rest = match.group(1), match.group(2).strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {number}: unexpected text after quoted value")
        if body[0] == '"':
            value = re.sub(r'\\(["\\])', r"\1", value)
        return value, rest
    comment = _COMMENT_RE.search(raw)
    if comment is None:
        return raw.strip(), ""
    return raw[: comment.start()].strip(), raw[comment.start() :].strip()


def _annotation(comment: str, number: int) -> str | None:
    found = {name.lower() for name in _ANNOTATION_RE.findall(comment)}
    if not found:
        return None
    if len(found) > 1 or not found <= set(TYPES):
        raise EnvExampleError(f"line {number}: type annotation must be one of {', '.join(TYPES)}")
    return found.pop()


def parse_env_example(text: str) -> dict[str, EnvExampleEntry]:
    """Parse ``.env.example`` text into entries keyed by variable name.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: When a line or its type annotation is malformed.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    entries: dict[str, EnvExampleEntry] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise EnvExampleError(f"line {number}: expected KEY=VALUE")
        key = match.group(1)
        value, comment = _split_value(match.group(2), number)
        var_type = _annotation(comment, number)
        previous = entries.get(key)
        secret = (
            var_type == "secret"
            or is_sensitive_name(key)
            or (previous is not None and previous.secret)
        )
        entries[key] = EnvExampleEntry(key, value, var_type, number, secret)
    return entries


def _matches_type(value: str, var_type: str | None) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value))
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        if any(char.isspace() for char in value):
            return False
        try:
            parts = urlsplit(value)
            parts.port  # raises ValueError for an unusable port
        except ValueError:
            return False
        return bool(parts.scheme and parts.hostname)
    return True


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvContractReport:
    """Check ``candidate`` against the ``.env.example`` text ``example_text``.

    Raises:
        TypeError: When ``example_text`` is not a string, ``candidate`` is not a
            mapping, or one of its keys or values is not a string.
        EnvExampleError: When the template cannot be parsed.
    """
    entries = parse_env_example(example_text)
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str):
            raise TypeError(f"candidate keys must be strings, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate value of {key!r} must be a string, got {type(value).__name__}")

    def is_secret(key: str) -> bool:
        entry = entries.get(key)
        return is_sensitive_name(key) or (entry is not None and entry.secret)

    secrets = {value for key, value in candidate.items() if value and is_secret(key)}
    secrets.update(entry.value for entry in entries.values() if entry.value and entry.secret)

    diagnostics: list[EnvDiagnostic] = []
    for key in sorted(entries.keys() - candidate.keys()):
        diagnostics.append(
            EnvDiagnostic(MISSING, key, entries[key].type, None, f"required key {key!r} is not set")
        )
    for key in sorted(candidate.keys() - entries.keys()):
        diagnostics.append(
            EnvDiagnostic(EXTRA, key, None, None, f"key {key!r} is not documented in .env.example")
        )
    for key in sorted(entries.keys() & candidate.keys()):
        value = candidate[key]
        var_type = entries[key].type
        if _matches_type(value, var_type):
            continue
        hidden = is_secret(key) or any(secret in value for secret in secrets)
        shown = MASK if hidden else value
        diagnostics.append(
            EnvDiagnostic(
                TYPE_MISMATCH,
                key,
                var_type,
                shown,
                f"value of {key!r} is not a valid {var_type}: {shown!r}",
            )
        )
    return EnvContractReport(tuple(diagnostics))
