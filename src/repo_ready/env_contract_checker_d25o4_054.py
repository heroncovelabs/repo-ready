"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvEntry` declarations and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning a sorted list of :class:`EnvDiagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Declarations are ``KEY=value`` with an optional leading ``export``.
- Values may be bare, ``'single quoted'`` (literal) or ``"double quoted"``
  (``\\"``, ``\\\\`` and ``\\n`` escapes).  A ``#`` preceded by whitespace
  after a bare value, or anywhere after a closing quote, starts an inline
  comment.
- The inline comment may carry ``type: int|bool|url|secret`` and the word
  ``optional``, e.g. ``PORT=8000  # type: int, optional``.  Unannotated keys
  are free-form strings; every key is required unless marked ``optional``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number.

Diagnostics
-----------
- ``missing``: a required key is absent from the candidate;
- ``undocumented``: the candidate has a key the contract does not declare;
- ``type_mismatch``: a value does not match its declared type.

Values of ``secret``-typed keys and of keys whose name looks sensitive
(``PASSWORD``, ``TOKEN``, ``API_KEY`` ...) are always rendered as
:data:`MASK`, so raw secrets never appear in diagnostic output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlsplit

MASK = "***"
TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|CREDENTIAL|PRIVATE|"
    r"(?:^|_)(?:API_?)?KEY(?:$|_)|(?:^|_)AUTH(?:$|_)|(?:^|_)PWD(?:$|_)|"
    r"(?:^|_)DSN(?:$|_)|COOKIE",
    re.IGNORECASE,
)
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvEntry:
    """One key declared in a ``.env.example`` file."""

    key: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)


@dataclass(frozen=True, order=True)
class EnvDiagnostic:
    """A contract violation; ``message`` never contains a raw secret."""

    key: str
    code: str
    message: str


def is_sensitive(key: str, entry: EnvEntry | None = None) -> bool:
    """Return whether the value of ``key`` must be masked."""
    if entry is not None and entry.type == "secret":
        return True
    return bool(_SENSITIVE_RE.search(key))


def mask_value(key: str, value: str, entry: EnvEntry | None = None) -> str:
    """Render ``value`` for diagnostics, masking sensitive values."""
    return MASK if is_sensitive(key, entry) else repr(value)


def _parse_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split ``raw`` into its unquoted value and inline comment text."""
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        index = 1
        while index < len(raw):
            char = raw[index]
            if char == quote:
                rest = raw[index + 1 :].strip()
                if rest and not rest.startswith("#"):
                    raise ValueError(f"line {lineno}: unexpected text after quoted value")
                return "".join(chars), rest[1:]
            if quote == '"' and char == "\\" and raw[index + 1 : index + 2] in _ESCAPES:
                index += 1
                char = _ESCAPES[raw[index]]
            chars.append(char)
            index += 1
        raise ValueError(f"line {lineno}: unterminated quoted value")
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by variable name."""
    entries: dict[str, EnvEntry] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if key in entries:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        default, comment = _parse_value(raw.strip(), lineno)
        type_match = _TYPE_RE.search(comment)
        type_name = type_match.group(1).lower() if type_match else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {type_name!r} for {key}")
        entries[key] = EnvEntry(
            key=key,
            type=type_name,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
            default=default,
        )
    return entries


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return re.fullmatch(r"[+-]?\d+", value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def check_env_contract(
    entries: Mapping[str, EnvEntry], candidate: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Validate ``candidate`` against ``entries``; return sorted diagnostics."""
    diagnostics: list[EnvDiagnostic] = []
    for key, entry in entries.items():
        if key not in candidate:
            if entry.required:
                diagnostics.append(
                    EnvDiagnostic(key, "missing", f"{key}: required {entry.type} key is missing")
                )
            continue
        value = candidate[key]
        if not _matches_type(value, entry.type):
            shown = mask_value(key, value, entry)
            diagnostics.append(
                EnvDiagnostic(key, "type_mismatch", f"{key}: expected {entry.type}, got {shown}")
            )
    for key in candidate:
        if key not in entries:
            shown = mask_value(key, candidate[key])
            diagnostics.append(
                EnvDiagnostic(
                    key, "undocumented", f"{key}: undocumented key not in .env.example (value {shown})"
                )
            )
    return sorted(diagnostics)


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line, or ``OK`` when there are none."""
    if not diagnostics:
        return "OK"
    return "\n".join(f"[{d.code}] {d.message}" for d in diagnostics)
