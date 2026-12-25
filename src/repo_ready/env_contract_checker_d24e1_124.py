"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an :class:`EnvContract`;
:func:`validate_env` compares a candidate mapping (for example ``os.environ``)
with it and returns an :class:`EnvReport` of sorted :class:`EnvIssue` items.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=VALUE``, optionally prefixed with ``export``.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``; a key may appear only once.
- Values are unquoted, ``'single quoted'`` (literal) or ``"double quoted"``
  (``\\"``, ``\\\\`` and ``\\n`` escapes).  An unquoted value ends at the first
  ``#`` preceded by whitespace; a ``#`` inside quotes is part of the value.
- The inline comment after a value may carry a type annotation,
  ``# type: int`` (one of ``str``, ``int``, ``bool``, ``url``, ``secret``;
  default ``str``), and the word ``optional`` to mark the key as not required.
  Every other documented key is required.

Diagnostics
-----------
Issues are ``missing`` (a required key is absent), ``extra`` (a key the
contract does not document) and ``type_mismatch`` (a value that does not parse
as the annotated type).  No diagnostic ever holds the raw value of a
``secret``-annotated key or of a key whose name looks sensitive (see
:data:`SENSITIVE_NAME`): such values are rendered as :data:`MASK`.  Parse
errors report line numbers only, never line content.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "SENSITIVE_NAME",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContract",
    "EnvEntry",
    "EnvIssue",
    "EnvReport",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
    "validate_env",
]

#: Issue kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported type annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement for every masked value; fixed so it leaks no length.
MASK = "********"

#: Key names whose values are always masked, regardless of annotation.
SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|CREDENTIAL|PRIVATE|AUTH|COOKIE|SESSION|SALT"
    r"|API_?KEY|ACCESS_?KEY|SIGNING_?KEY|ENCRYPTION_?KEY|(?:^|_)KEY$|(?:^|_)PWD$|(?:^|_)DSN$",
    re.IGNORECASE,
)

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvEntry:
    """One documented key: its example value, type, requirement and source line."""

    key: str
    example: str = field(repr=False)
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive(self.key)


@dataclass(frozen=True)
class EnvContract:
    """The parsed ``.env.example``: entries in file order."""

    entries: tuple[EnvEntry, ...]

    def get(self, key: str) -> EnvEntry | None:
        return next((entry for entry in self.entries if entry.key == key), None)

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(entry.key for entry in self.entries)


@dataclass(frozen=True)
class EnvIssue:
    """One diagnostic.  ``message`` is already masked and safe to print."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvReport:
    """All issues found by :func:`validate_env`, sorted by kind then key."""

    issues: tuple[EnvIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    def format(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(f"{issue.kind}: {issue.message}" for issue in self.issues)


def is_sensitive(key: str) -> bool:
    """Whether ``key`` names a value that must never be shown."""
    return bool(SENSITIVE_NAME.search(key))


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when ``sensitive``."""
    return MASK if sensitive else repr(value)


def _parse_double_quoted(text: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, rest)`` for ``text`` that starts after an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            following = text[index + 1]
            chars.append(_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == '"':
            return "".join(chars), text[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        if raw[0] == '"':
            value, rest = _parse_double_quoted(raw[1:], line_no)
        else:
            close = raw.find("'", 1)
            if close < 0:
                raise ValueError(f"line {line_no}: unterminated single-quoted value")
            value, rest = raw[1:close], raw[close + 1 :]
        rest = rest.strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, rest[1:]
    if raw.startswith("#"):
        return "", raw[1:]
    match = re.search(r"\s#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :]


def _annotation(comment: str, line_no: int) -> tuple[str, bool]:
    """Return ``(type, required)`` from an inline comment."""
    match = _TYPE_ANNOTATION.search(comment)
    value_type = match.group(1).lower() if match else "str"
    if value_type not in TYPES:
        raise ValueError(f"line {line_no}: unknown type annotation {value_type!r}")
    return value_type, not _OPTIONAL.search(comment)


def parse_env_example(text: str) -> EnvContract:
    """Parse ``.env.example`` text into an :class:`EnvContract`.

    Raises:
        ValueError: On a malformed line, an invalid or duplicate key, an
            unterminated quote or an unknown type annotation.  Messages name
            the line number but never repeat its content.
    """
    entries: list[EnvEntry] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw = stripped.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: invalid key name")
        if key in seen:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        seen.add(key)
        value, comment = _split_value(raw, line_no)
        value_type, required = _annotation(comment, line_no)
        entries.append(EnvEntry(key, value, value_type, required, line_no))
    return EnvContract(tuple(entries))


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return bool(_INT.fullmatch(value.strip()))
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return True


def validate_env(contract: EnvContract, env: Mapping[str, str]) -> EnvReport:
    """Compare ``env`` with ``contract`` and return a masked :class:`EnvReport`."""
    issues: list[EnvIssue] = []
    for entry in contract.entries:
        if entry.key not in env:
            if entry.required:
                issues.append(
                    EnvIssue(MISSING, entry.key, f"{entry.key} is required ({entry.type}) but not set")
                )
            continue
        value = env[entry.key]
        if not _matches_type(value, entry.type):
            shown = mask_value(value, entry.sensitive)
            issues.append(
                EnvIssue(
                    TYPE_MISMATCH,
                    entry.key,
                    f"{entry.key}={shown} is not a valid {entry.type}",
                )
            )
    documented = set(contract.keys)
    for key in env:
        if key not in documented:
            issues.append(EnvIssue(EXTRA, key, f"{key} is set but not documented in .env.example"))
    issues.sort(key=lambda issue: (_KIND_ORDER[issue.kind], issue.key))
    return EnvReport(tuple(issues))
