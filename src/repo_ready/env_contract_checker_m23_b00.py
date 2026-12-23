"""Check a candidate runtime environment against a ``.env.example`` contract.

Pure standard library.  Nothing is executed, expanded or read from the process
environment: the caller passes the example text and the candidate mapping, and
the same inputs always produce the same report.

Example file syntax
-------------------
- blank lines and ``#`` comment lines are ignored;
- ``KEY=value``, optionally prefixed with ``export``;
- single-quoted values are literal; double-quoted values understand the escapes
  ``\\n``, ``\\r``, ``\\t``, ``\\"`` and ``\\\\``;
- in unquoted values ``#`` starts a comment only after whitespace;
- an inline ``# type: int|bool|url|secret`` comment annotates the type.  A key
  without an annotation is a free-form string.

Each value is a single line and ``${NAME}`` is not interpolated.  Malformed
lines, unknown types and duplicate keys raise :class:`EnvParseError`.

Every documented key is required.  A candidate key that is not documented is
reported as extra.

Masking
-------
Raw values of keys that are annotated ``secret`` or have a sensitive name never
appear in diagnostics, reports, ``repr`` output or parse errors; they are shown
as :data:`MASK`.  Undocumented keys are always masked, as are values that carry
URL credentials or query strings, or that overlap a sensitive value.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvDiagnostic",
    "EnvEntry",
    "EnvParseError",
    "EnvReport",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
    "parse_env_example_file",
]

MASK = "********"

MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds, in report order.
KINDS: tuple[str, ...] = (MISSING_KEY, TYPE_MISMATCH, EXTRA_KEY)

#: Types that can be annotated; unannotated keys have type ``"str"``.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

_ASSIGNMENT = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_.-]*)\s*=(.*)", re.DOTALL)
_ANNOTATION = re.compile(r"#\s*type\s*:\s*([^\s#;,]*)", re.IGNORECASE)
_COMMENT_START = re.compile(r"\s#")
_INT = re.compile(r"[+-]?[0-9]+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}

_SENSITIVE_WORDS = frozenset(
    {
        "auth", "cert", "cookie", "cred", "creds", "dsn", "jwt", "key", "keys",
        "pass", "pat", "private", "pwd", "salt", "session", "signature",
    }
)
_SENSITIVE_FRAGMENTS = (
    "apikey", "credential", "passphrase", "passwd", "password", "privatekey",
    "secret", "token",
)
_NAME_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")


class EnvParseError(ValueError):
    """A malformed example file.  The message never quotes file content."""


@dataclass(frozen=True)
class EnvEntry:
    """One documented key.  ``example`` is hidden from ``repr``."""

    key: str
    type: str
    line: int
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation.

    ``value`` is already safe to display: :data:`MASK`, an escaped
    non-sensitive value, or ``""`` for a missing key.
    """

    kind: str
    key: str
    expected: str
    value: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "key": self.key,
            "expected": self.expected,
            "value": self.value,
            "message": self.message,
        }


@dataclass(frozen=True)
class EnvReport:
    """Diagnostics sorted by kind (in :data:`KINDS` order) and then key."""

    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "diagnostics": [item.to_dict() for item in self.diagnostics]}

    def format_text(self) -> str:
        if self.ok:
            return "environment contract: ok"
        lines = [f"environment contract: {len(self.diagnostics)} problem(s)"]
        lines.extend(f"  [{item.kind}] {item.message}" for item in self.diagnostics)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Whether a variable name suggests that its value is confidential."""
    lowered = name.lower()
    compact = re.sub(r"[_.-]", "", lowered)
    if any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS):
        return True
    words = set(re.split(r"[^a-z]+", lowered))
    words.update(word.lower() for word in _NAME_WORD.findall(name))
    return not _SENSITIVE_WORDS.isdisjoint(words)


def _split_value(raw: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    text = raw.lstrip()
    if text[:1] in ("'", '"'):
        quote = text[0]
        chars: list[str] = []
        index = 1
        while index < len(text):
            char = text[index]
            if char == quote:
                rest = text[index + 1 :].strip()
                if rest and not rest.startswith("#"):
                    raise EnvParseError(f"line {number}: unexpected text after closing quote")
                return "".join(chars), rest
            if quote == '"' and char == "\\" and index + 1 < len(text):
                following = text[index + 1]
                chars.append(_ESCAPES.get(following, char + following))
                index += 2
                continue
            chars.append(char)
            index += 1
        raise EnvParseError(f"line {number}: unterminated quoted value")

    # An annotation may follow "=" directly: it is never meant as the value.
    if _ANNOTATION.match(text):
        return "", text
    comment = _COMMENT_START.search(raw)
    if comment is None:
        return raw.strip(), ""
    return raw[: comment.start()].strip(), raw[comment.start() :].strip()


def _annotated_type(comment: str, number: int) -> str:
    found = {name.lower() for name in _ANNOTATION.findall(comment)}
    if not found:
        return "str"
    if len(found) > 1:
        raise EnvParseError(f"line {number}: conflicting type annotations")
    name = found.pop()
    if name not in TYPES:
        raise EnvParseError(f"line {number}: unknown type, expected one of {', '.join(TYPES)}")
    return name


def parse_env_example(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env.example`` text into entries, in file order."""
    if not isinstance(text, str):
        raise TypeError(f"example must be a string, got {type(text).__name__}")
    entries: dict[str, EnvEntry] = {}
    for number, line in enumerate(text.removeprefix("\ufeff").split("\n"), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT.fullmatch(line.rstrip("\r").lstrip())
        if match is None:
            raise EnvParseError(f"line {number}: expected KEY=value")
        key = match.group(1)
        if key in entries:
            raise EnvParseError(f"line {number}: duplicate key {key}")
        value, comment = _split_value(match.group(2), number)
        entries[key] = EnvEntry(key, _annotated_type(comment, number), number, value)
    return tuple(entries.values())


def parse_env_example_file(path: str | Path) -> tuple[EnvEntry, ...]:
    """Parse a UTF-8 example file.  Read errors raise :class:`OSError`."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # The original error carries the file bytes, so drop it.
        raise EnvParseError("example file is not valid UTF-8") from None
    return parse_env_example(text)


def _is_url(value: str) -> bool:
    if any(char.isspace() or not char.isprintable() for char in value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # raises ValueError for a non-numeric or out-of-range port
    except ValueError:
        return False
    if parts.scheme == "file":
        return bool(parts.path)
    return bool(parts.scheme and parts.hostname)


def _matches(value: str, kind: str) -> bool:
    if kind == "int":
        return _INT.fullmatch(value) is not None
    if kind == "bool":
        return value.lower() in _BOOLS
    if kind == "url":
        return _is_url(value)
    if kind == "secret":
        return bool(value.strip())
    return True


def _display(value: str, secrets: Iterable[str]) -> str:
    """Render a value of a non-sensitive key, masking anything risky."""
    if "@" in value or "?" in value:
        return MASK
    for secret in secrets:
        if secret in value or (len(value) >= 4 and value in secret):
            return MASK
    shown = value if len(value) <= 40 else value[:40] + "..."
    return repr(shown)


def check_env_contract(
    example: str | Iterable[EnvEntry], candidate: Mapping[str, str]
) -> EnvReport:
    """Validate ``candidate`` against example text or parsed entries."""
    entries = parse_env_example(example) if isinstance(example, str) else tuple(example)
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    if not all(isinstance(key, str) for key in candidate):
        raise TypeError("candidate keys must be strings")

    documented = {entry.key: entry for entry in entries}
    sensitive = {key for key, entry in documented.items() if entry.sensitive}
    sensitive.update(key for key in candidate if key not in documented or is_sensitive_name(key))
    secrets = {
        value for key in sensitive if isinstance(value := candidate.get(key), str) and value
    }
    secrets.update(entry.example for entry in entries if entry.sensitive and entry.example)

    found: list[EnvDiagnostic] = []
    for key, entry in documented.items():
        if key not in candidate:
            message = f"{key}: missing required key (expected {entry.type})"
            found.append(EnvDiagnostic(MISSING_KEY, key, entry.type, "", message))
            continue
        value = candidate[key]
        if isinstance(value, str) and _matches(value, entry.type):
            continue
        if entry.sensitive or not isinstance(value, str):
            shown = MASK
        else:
            shown = _display(value, secrets)
        message = f"{key}: expected {entry.type}, got {shown}"
        found.append(EnvDiagnostic(TYPE_MISMATCH, key, entry.type, shown, message))

    for key in candidate:
        if key not in documented:
            label = key if key.isprintable() else repr(key)
            message = f"{label}: undocumented key (value {MASK})"
            found.append(EnvDiagnostic(EXTRA_KEY, key, "", MASK, message))

    found.sort(key=lambda item: (KINDS.index(item.kind), item.key))
    return EnvReport(tuple(found))
