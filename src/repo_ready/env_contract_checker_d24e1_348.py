"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvEntry` declarations and
:func:`check_env_contract` compares a candidate mapping (such as
``os.environ``) with them, returning sorted :class:`EnvDiagnostic` items.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=value``, optionally prefixed with ``export``.
- Values may be unquoted, ``"double quoted"`` (supporting ``\\"``, ``\\\\``
  and ``\\n`` escapes) or ``'single quoted'`` (taken literally).  A ``#``
  inside quotes is part of the value; outside quotes, a ``#`` that starts the
  value or follows whitespace opens an inline comment.
- An inline comment may carry ``type: int|bool|url|secret`` and the word
  ``optional``, for example ``PORT=8080  # type: int, optional``.  Untyped
  keys accept any string.  Keys are required unless marked ``optional``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`.
Error messages cite the line number only, never the line content.

Masking
-------
A value is sensitive when its key is annotated ``type: secret`` or its name
looks sensitive (contains ``SECRET``, ``PASSWORD``, ``TOKEN``, ``API_KEY``,
``PRIVATE_KEY``, ``CREDENTIAL`` and similar).  Sensitive values are replaced
by :data:`MASK` in every diagnostic, including diagnostics for undocumented
keys, so raw values never reach the output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvDiagnostic",
    "EnvEntry",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported inline type annotations; ``str`` is the default for untyped keys.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Fixed replacement for sensitive values; it does not reveal their length.
MASK = "****"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT = re.compile(r"export\s+")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIAL|AUTH|COOKIE|SESSION_?KEY|SIGNING_?KEY|ENCRYPTION_?KEY",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?[0-9]+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvEntry:
    """One key declared in a ``.env.example`` file."""

    key: str
    default: str
    type: str
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``value`` is already masked when sensitive."""

    kind: str
    key: str
    message: str
    value: str | None = None

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` names a value that looks like a credential."""
    return _SENSITIVE_NAME.search(key) is not None


def _parse_double_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, remainder)`` for text following an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(rest):
        char = rest[index]
        if char == "\\" and index + 1 < len(rest) and rest[index + 1] in _DOUBLE_QUOTE_ESCAPES:
            chars.append(_DOUBLE_QUOTE_ESCAPES[rest[index + 1]])
            index += 2
            continue
        if char == '"':
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    raw = raw.lstrip()
    if raw[:1] in ("'", '"'):
        if raw[0] == '"':
            value, remainder = _parse_double_quoted(raw[1:], line_no)
        else:
            close = raw.find("'", 1)
            if close < 0:
                raise ValueError(f"line {line_no}: unterminated single-quoted value")
            value, remainder = raw[1:close], raw[close + 1 :]
        remainder = remainder.strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, remainder[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env.example`` text into declarations, in file order.

    Raises:
        ValueError: On a malformed line, an unknown type annotation or a
            duplicate key.  Messages never include line content.
    """
    entries: list[EnvEntry] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        export = _EXPORT.match(stripped)
        if export is not None:
            stripped = stripped[export.end() :]
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or _KEY.fullmatch(key) is None:
            raise ValueError(f"line {line_no}: expected KEY=value")
        if key in seen:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        seen.add(key)
        default, comment = _split_value(raw_value, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for key {key!r}")
        required = _OPTIONAL.search(comment) is None
        entries.append(EnvEntry(key, default, value_type, required, line_no))
    return tuple(entries)


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value) is not None
    if value_type == "bool":
        return value.lower() in _BOOLS
    if value_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    contract: str | Iterable[EnvEntry], candidate: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Validate ``candidate`` against ``contract``.

    Args:
        contract: ``.env.example`` text or entries from :func:`parse_env_example`.
        candidate: The runtime mapping to check, for example ``os.environ``.

    Returns:
        Diagnostics sorted by kind (:data:`KINDS` order) and key: required
        keys absent from ``candidate``, ``candidate`` keys the contract does not
        document, and values that do not match their declared type.  Sensitive
        values appear only as :data:`MASK`.

    Raises:
        TypeError: When a candidate key or value is not a string.
    """
    entries = parse_env_example(contract) if isinstance(contract, str) else tuple(contract)
    declared = {entry.key: entry for entry in entries}
    diagnostics: list[EnvDiagnostic] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
        entry = declared.get(key)
        if entry is None:
            shown = _display(value, is_sensitive_name(key))
            diagnostics.append(
                EnvDiagnostic(EXTRA, key, f"undocumented key (value {shown})", shown)
            )
        elif not _matches_type(value, entry.type):
            shown = _display(value, entry.sensitive)
            diagnostics.append(
                EnvDiagnostic(TYPE_MISMATCH, key, f"expected {entry.type}, got {shown}", shown)
            )
    for entry in entries:
        if entry.required and entry.key not in candidate:
            diagnostics.append(
                EnvDiagnostic(MISSING, entry.key, f"required key is missing (line {entry.line})")
            )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: Iterable[EnvDiagnostic]) -> str:
    """Render diagnostics one per line; the result is empty when there are none."""
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
