"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvEntry` records and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning sorted :class:`EnvDiagnostic` records.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\`` and ``\\n`` escapes are decoded).
- An inline comment starts with ``#`` after a quoted value or after whitespace
  following an unquoted value, so ``https://host/#frag`` keeps its fragment.
- The inline comment may carry ``type: int``, ``type: bool``, ``type: url``,
  ``type: secret`` or ``type: str`` (the default), and the word ``optional``
  to mark a key that need not be present, e.g. ``PORT=8080  # type: int, optional``.

Malformed lines raise :class:`ValueError` naming the line number and never
the value.

Diagnostics
-----------
``missing`` (a required key is absent), ``extra`` (a key the contract does not
document) and ``type_mismatch`` (a value that does not match its declared
type).  Diagnostics are sorted by kind in :data:`KINDS` order, then key.  Values
of secret-typed or sensitive-named keys are replaced by :data:`MASK`, and URL
passwords are masked too, so raw secrets never reach diagnostic output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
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
    "load_env_example",
    "parse_env_example",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
MASK = "***"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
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
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file."""

    key: str
    default: str
    type: str
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` never contains a raw secret."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` looks like it holds a credential (``DB_PASSWORD``, ``API_KEY``...)."""
    return any(token in _SENSITIVE_TOKENS for token in key.upper().split("_"))


def _parse_double_quoted(body: str, line_no: int) -> tuple[str, str]:
    """Decode a double-quoted value starting after the opening quote; return ``(value, rest)``."""
    chars: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body):
            following = body[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == '"':
            return "".join(chars), body[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, inline_comment)`` for the text after ``=``."""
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


def parse_env_example(text: str) -> list[EnvEntry]:
    """Parse ``.env.example`` text into entries, in file order.

    Raises:
        ValueError: On a line without ``=``, an invalid or duplicate key, an
            unterminated quote, text after a closing quote or an unknown type.
    """
    entries: list[EnvEntry] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {line_no}: expected KEY=value")
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: invalid key {key!r}")
        if key in seen:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(raw_value, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for {key!r}")
        seen.add(key)
        entries.append(
            EnvEntry(
                key=key,
                default=value,
                type=value_type,
                required=_OPTIONAL.search(comment) is None,
                line=line_no,
            )
        )
    return entries


def load_env_example(path: str | Path) -> list[EnvEntry]:
    """Read and parse a ``.env.example`` file as UTF-8."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _is_url(value: str) -> bool:
    if not value or any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(parts.scheme and parts.netloc)


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        return _is_url(value)
    return True


def _display(entry: EnvEntry, value: str) -> str:
    """Return ``value`` safe for diagnostics: masked if sensitive, URL password hidden."""
    if entry.sensitive:
        return MASK
    if entry.type == "url":
        try:
            parts = urlsplit(value)
            password = parts.password
        except ValueError:
            return MASK
        if password is not None:
            netloc = parts.netloc.replace(f":{password}@", f":{MASK}@", 1)
            return repr(parts._replace(netloc=netloc).geturl())
    return repr(value)


def check_env_contract(
    entries: Iterable[EnvEntry],
    env: Mapping[str, str],
    ignore_extra: Iterable[str] = (),
) -> list[EnvDiagnostic]:
    """Validate ``env`` against the documented ``entries``.

    Args:
        entries: Entries from :func:`parse_env_example`.
        env: The candidate mapping of key to string value.
        ignore_extra: Undocumented keys not to report as ``extra`` (for
            example ``PATH`` when checking ``os.environ``).

    Returns:
        Diagnostics sorted by kind in :data:`KINDS` order, then key.

    Raises:
        TypeError: When a key or value in ``env`` is not a string.
    """
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"env keys and values must be strings, got key {key!r}")
    documented = {entry.key: entry for entry in entries}
    ignored = set(ignore_extra)
    diagnostics: list[EnvDiagnostic] = []
    for key, entry in documented.items():
        if key not in env:
            if entry.required:
                message = f"{key} is required (documented on line {entry.line}) but not set"
                diagnostics.append(EnvDiagnostic(MISSING, key, message))
        elif not _matches_type(env[key], entry.type):
            message = f"{key} must be {entry.type}, got {_display(entry, env[key])}"
            diagnostics.append(EnvDiagnostic(TYPE_MISMATCH, key, message))
    for key in env:
        if key not in documented and key not in ignored:
            message = f"{key} is set but not documented in .env.example"
            diagnostics.append(EnvDiagnostic(EXTRA, key, message))
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: Iterable[EnvDiagnostic]) -> str:
    """Render diagnostics one per line; an empty string when there are none."""
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
