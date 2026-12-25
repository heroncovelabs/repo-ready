"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same, sorted diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=value`` with an optional ``export`` prefix.  Keys must
  match ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- Values may be single- or double-quoted; a ``#`` inside quotes is part of the
  value.  For unquoted values an inline comment starts at whitespace followed
  by ``#``.
- An inline comment may carry a type annotation: ``# type: int``, ``bool``,
  ``url``, ``secret`` or ``str``.  A trailing ``?`` (``# type: int?``) marks
  the key optional; every other key is required.  Unannotated keys are ``str``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number.  Example values never appear in diagnostics.

Diagnostics
-----------
:func:`check_env_contract` reports ``missing_key`` (a required key is absent),
``extra_key`` (a key the contract does not document) and ``type_mismatch`` (a
value does not satisfy its declared type).  Values of ``secret``-annotated keys
and of keys with sensitive names (``PASSWORD``, ``TOKEN``, ``API_KEY``, ...)
are always rendered as :data:`MASK`, so raw secrets never reach the output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Tuple
from urllib.parse import urlsplit

MASK = "****"
VALID_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype:\s*([A-Za-z]+)(\?)?")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = frozenset(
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


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file.

    ``example`` is the unquoted example value; it is excluded from ``repr`` so
    it cannot leak through debug output.
    """

    key: str
    type: str
    required: bool
    line: int
    example: str = field(default="", repr=False)

    @property
    def is_secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never contains a raw secret."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


def is_sensitive_name(key: str) -> bool:
    """Return whether ``key`` looks like it names a credential."""
    parts = key.upper().split("_")
    return any(part in _SENSITIVE_PARTS for part in parts)


def _split_value(rest: str, line_no: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        value, tail = rest[1:end], rest[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, tail[1:].strip()
    match = re.search(r"(^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :].strip()


def parse_env_example(text: str) -> Dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order."""
    entries: Dict[str, EnvEntry] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=value")
        if key in entries:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        example, comment = _split_value(rest, line_no)
        type_name, required = "str", True
        annotation = _TYPE_RE.search(comment)
        if annotation is not None:
            type_name = annotation.group(1).lower()
            required = annotation.group(2) is None
            if type_name not in VALID_TYPES:
                raise ValueError(f"line {line_no}: unknown type {annotation.group(1)!r}")
        entries[key] = EnvEntry(
            key=key, type=type_name, required=required, line=line_no, example=example
        )
    return entries


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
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


def _display(value: object, secret: bool) -> str:
    return MASK if secret else repr(value)


def check_env_contract(
    contract: Mapping[str, EnvEntry], candidate: Mapping[str, object]
) -> List[Diagnostic]:
    """Validate ``candidate`` against ``contract`` and return sorted diagnostics."""
    diagnostics: List[Diagnostic] = []
    for key, entry in contract.items():
        if key not in candidate:
            if entry.required:
                diagnostics.append(
                    Diagnostic("missing_key", key, f"required {entry.type} key is not set")
                )
            continue
        value = candidate[key]
        if not isinstance(value, str) or not _matches_type(value, entry.type):
            shown = _display(value, entry.is_secret)
            diagnostics.append(
                Diagnostic("type_mismatch", key, f"expected {entry.type}, got {shown}")
            )
    for key in candidate:
        if key not in contract:
            shown = _display(candidate[key], is_sensitive_name(key))
            diagnostics.append(
                Diagnostic("extra_key", key, f"undocumented key with value {shown}")
            )
    return sorted(diagnostics, key=lambda d: (d.key, d.code))


def check_env_file(text: str, candidate: Mapping[str, object]) -> List[Diagnostic]:
    """Parse ``.env.example`` ``text`` and validate ``candidate`` against it."""
    return check_env_contract(parse_env_example(text), candidate)


def format_diagnostics(diagnostics: List[Diagnostic]) -> str:
    """Render diagnostics one per line."""
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
