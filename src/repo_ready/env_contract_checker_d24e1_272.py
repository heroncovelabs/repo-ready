"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvEntry` declarations and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning sorted :class:`EnvFinding` diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=value``, optionally prefixed with ``export``.
- Values may be unquoted, ``"double quoted"`` (``\\"``, ``\\\\`` and ``\\n``
  escapes) or ``'single quoted'`` (literal).  An unquoted value ends at the
  first ``#`` preceded by whitespace.
- An inline comment may annotate the key: ``# type: int``, ``# type: bool``,
  ``# type: url`` or ``# type: secret``; keys without an annotation are plain
  strings.  The word ``optional`` in the inline comment marks the key as not
  required, e.g. ``PORT=8080  # type: int, optional``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
whose message names the line number and key but never the value.

Findings and masking
--------------------
Findings have a ``kind`` from :data:`KINDS` (``missing``, ``extra``,
``type_mismatch``), the ``key`` and a ``message``, and are sorted by kind then
key.  A value is shown in a message only for type mismatches, and is replaced
with :data:`MASK` when the key is annotated ``secret`` or its name looks
sensitive (see :func:`is_sensitive_name`), so raw secrets never appear in
diagnostics.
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
    "EnvFinding",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported ``# type:`` annotations; ``str`` is the default.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Fixed placeholder for masked values; it does not reveal the value's length.
MASK = "****"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_TOKENS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvEntry:
    """One key declared in ``.env.example``.

    ``default`` is the example value; it is left out of ``repr`` so a secret
    example never leaks through logging of the entry.
    """

    key: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvFinding:
    """One diagnostic from :func:`check_env_contract`."""

    kind: str
    key: str
    message: str


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` names a credential, e.g. ``DB_PASSWORD`` or ``API_TOKEN``."""
    return any(token in _SENSITIVE_TOKENS for token in key.upper().split("_"))


def mask_value(key: str, value: str, *, secret: bool = False) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` if it must stay hidden."""
    if secret or is_sensitive_name(key):
        return MASK
    return repr(value)


def _parse_double_quoted(body: str, lineno: int, key: str) -> tuple[str, str]:
    """Return ``(value, rest)`` for text following an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            following = body[index + 1]
            chars.append(_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == '"':
            return "".join(chars), body[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated quoted value for {key}")


def _parse_value(raw: str, lineno: int, key: str) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    text = raw.lstrip()
    if text.startswith('"'):
        value, rest = _parse_double_quoted(text[1:], lineno, key)
    elif text.startswith("'"):
        close = text.find("'", 1)
        if close < 0:
            raise ValueError(f"line {lineno}: unterminated quoted value for {key}")
        value, rest = text[1:close], text[close + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", text)
        if match is None:
            return text.strip(), ""
        return text[: match.start()].strip(), text[match.end() :]
    rest = rest.strip()
    if not rest:
        return value, ""
    if not rest.startswith("#"):
        raise ValueError(f"line {lineno}: unexpected text after quoted value for {key}")
    return value, rest[1:]


def _annotation(comment: str, lineno: int, key: str) -> tuple[str, bool]:
    """Return ``(type, required)`` from an inline comment."""
    match = _TYPE_ANNOTATION.search(comment)
    value_type = match.group(1).lower() if match else "str"
    if value_type not in TYPES:
        raise ValueError(f"line {lineno}: unknown type {value_type!r} for {key}")
    return value_type, _OPTIONAL.search(comment) is None


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an unterminated quote, an unknown
            ``# type:`` annotation or a duplicate key.
    """
    entries: dict[str, EnvEntry] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if key in entries:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _parse_value(raw, lineno, key)
        value_type, required = _annotation(comment, lineno, key)
        entries[key] = EnvEntry(key, value_type, required, lineno, value)
    return entries


def _is_valid_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", parts.scheme)) and bool(parts.netloc)


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return re.fullmatch(r"[+-]?\d+", value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if value_type == "url":
        return _is_valid_url(value.strip())
    if value_type == "secret":
        return value != ""
    return True


def check_env_contract(
    example: str | Mapping[str, EnvEntry], env: Mapping[str, str]
) -> list[EnvFinding]:
    """Compare ``env`` with the contract in ``example``.

    Args:
        example: ``.env.example`` text or the result of :func:`parse_env_example`.
        env: The candidate runtime mapping, e.g. ``os.environ``.

    Returns:
        Findings sorted by kind (:data:`KINDS` order) then key: required keys
        absent from ``env``, keys in ``env`` the example does not document, and
        values that do not match their declared type.  Values of secret or
        sensitive-named keys are shown as :data:`MASK`.
    """
    entries = parse_env_example(example) if isinstance(example, str) else example
    findings: list[EnvFinding] = []
    for key, entry in entries.items():
        if key not in env:
            if entry.required:
                findings.append(
                    EnvFinding(MISSING, key, f"{key}: required key is missing")
                )
            continue
        value = env[key]
        if not _matches_type(value, entry.type):
            shown = mask_value(key, value, secret=entry.sensitive)
            findings.append(
                EnvFinding(TYPE_MISMATCH, key, f"{key}: expected {entry.type}, got {shown}")
            )
    for key in env:
        if key not in entries:
            findings.append(
                EnvFinding(EXTRA, key, f"{key}: key is not documented in .env.example")
            )
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings as one ``kind: message`` line each, or ``OK`` when empty."""
    if not findings:
        return "OK"
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
