"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same, sorted diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=value``, optionally prefixed with ``export``.
- Values may be unquoted, ``"double quoted"`` (``\\"`` and ``\\\\`` escapes) or
  ``'single quoted'`` (literal).  A ``#`` inside quotes is part of the value.
- An inline comment starts at ``#`` after a quoted value, or at whitespace
  followed by ``#`` after an unquoted value.  It may carry a type annotation,
  ``# type: int``, with one of :data:`TYPES`; without one the type is ``str``.
  The word ``optional`` in the inline comment marks the key as not required.

Validation
----------
:func:`check_env_contract` reports, in :data:`KINDS` order and then by key:

- ``missing``: a required key that the candidate mapping lacks;
- ``extra``: a candidate key the contract does not document;
- ``type_mismatch``: a value that does not satisfy the annotated type.

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name looks
sensitive (see :func:`is_sensitive_name`).  Sensitive values are rendered as
:data:`MASK` in every message, and issues never store raw values, so no
diagnostic output can leak them.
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
    "TYPES",
    "TYPE_MISMATCH",
    "EnvEntry",
    "EnvIssue",
    "check_env_contract",
    "format_issues",
    "is_sensitive_name",
    "parse_env_example",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Issue kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types; ``str`` is the default for unannotated keys.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
MASK = "******"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH|DSN",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvEntry:
    """One documented key from a ``.env.example`` file."""

    key: str
    type: str = "str"
    required: bool = True
    line: int = 0
    # The example value may itself be sensitive, so keep it out of ``repr``.
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvIssue:
    """One contract violation; ``message`` never contains a sensitive value."""

    kind: str
    key: str
    message: str


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` looks like it names a credential (``DB_PASSWORD``, ``API_TOKEN``...)."""
    return _SENSITIVE_NAME.search(key) is not None


def _parse_double_quoted(text: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, rest)`` for ``text`` starting after an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text) and text[index + 1] in '"\\':
            chars.append(text[index + 1])
            index += 2
            continue
        if char == '"':
            return "".join(chars), text[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        if raw[0] == '"':
            value, rest = _parse_double_quoted(raw[1:], line_no)
        else:
            end = raw.find("'", 1)
            if end < 0:
                raise ValueError(f"line {line_no}: unterminated single-quoted value")
            value, rest = raw[1:end], raw[end + 1 :]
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


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an invalid or duplicate key, an
            unterminated quote, or an unknown type annotation.
    """
    entries: dict[str, EnvEntry] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: invalid key {key!r}")
        if key in entries:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(raw_value, line_no)
        annotation = _TYPE_ANNOTATION.search(comment)
        value_type = annotation.group(1).lower() if annotation else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for {key!r}")
        entries[key] = EnvEntry(
            key=key,
            type=value_type,
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
            default=value,
        )
    return entries


def _type_error(value_type: str, value: str) -> str | None:
    """Return why ``value`` does not satisfy ``value_type``, or ``None`` if it does."""
    if value_type == "int" and not _INT.fullmatch(value.strip()):
        return "expected an integer"
    if value_type == "bool" and value.strip().lower() not in _BOOLS:
        return "expected a boolean (" + "/".join(sorted(_BOOLS)) + ")"
    if value_type == "url":
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.netloc:
            return "expected a URL with scheme and host"
    if value_type == "secret" and not value:
        return "expected a non-empty secret"
    return None


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    contract: Mapping[str, EnvEntry], candidate: Mapping[str, str]
) -> list[EnvIssue]:
    """Validate ``candidate`` (e.g. ``os.environ``) against parsed ``contract`` entries.

    Returns:
        Issues sorted by kind (:data:`KINDS` order) and key; empty when valid.

    Raises:
        TypeError: When a candidate key or value is not a string.
    """
    issues: list[EnvIssue] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"candidate keys and values must be strings (key {key!r})")
        entry = contract.get(key)
        if entry is None:
            issues.append(EnvIssue(EXTRA, key, f"{key} is set but not documented in .env.example"))
            continue
        reason = _type_error(entry.type, value)
        if reason is not None:
            shown = _display(value, entry.sensitive)
            issues.append(
                EnvIssue(TYPE_MISMATCH, key, f"{key}={shown} has invalid type {entry.type}: {reason}")
            )
    for key, entry in contract.items():
        if entry.required and key not in candidate:
            issues.append(
                EnvIssue(MISSING, key, f"{key} is required by .env.example line {entry.line} but not set")
            )
    return sorted(issues, key=lambda issue: (_KIND_ORDER[issue.kind], issue.key))


def format_issues(issues: list[EnvIssue]) -> str:
    """Render issues as ``kind: message`` lines; ``"ok"`` when there are none."""
    if not issues:
        return "ok"
    return "\n".join(f"{issue.kind}: {issue.message}" for issue in issues)
