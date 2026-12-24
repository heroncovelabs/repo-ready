"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns
``.env.example`` text into :class:`EnvEntry` declarations and
:func:`check_env_contract` compares a candidate mapping (for example
``dict(os.environ)``) with them, returning a sorted list of
:class:`EnvDiagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=VALUE``, optionally prefixed with ``export``.  Keys
  match ``[A-Za-z_][A-Za-z0-9_]*`` and may be declared only once.
- A value may be single- or double-quoted; inside double quotes ``\\"`` and
  ``\\\\`` are unescaped.  An unquoted value ends at the first ``#`` that is
  preceded by whitespace.
- A trailing comment may annotate the entry: ``# type: int`` (one of
  :data:`TYPES`, default ``str``) and the word ``optional``, for example
  ``PORT=8080  # type: int, optional``.  Every other entry is required.

Diagnostics
-----------
A diagnostic has a ``kind`` (one of :data:`KINDS`), the ``key`` it concerns,
the displayed ``value`` and a ``message``:

- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key the example does not document;
- ``type_mismatch``: a value does not parse as its annotated type (a
  ``secret`` must be non-empty).

The value of a ``secret``-annotated key, or of any key whose name looks
sensitive (see :func:`is_sensitive_name`), is replaced by :data:`MASK` in
every diagnostic, so raw secret values never reach the output.  Diagnostics
are sorted by kind in :data:`KINDS` order, then key.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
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

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Value types an entry may be annotated with.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every masked value; it never reveals the length.
MASK = "********"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSW(?:OR)?D|PWD|TOKEN|CREDENTIAL|AUTH|PRIVATE|API_?KEY|ACCESS_?KEY|"
    r"SIGNING_?KEY|ENCRYPTION_?KEY|SESSION|COOKIE|SALT|DSN",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvEntry:
    """One declaration from a ``.env.example`` file."""

    key: str
    example: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        """Whether values of this entry must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One result of :func:`check_env_contract`; ``value`` is already masked."""

    kind: str
    key: str
    value: str | None
    message: str


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` names a value that looks like a credential."""
    return _SENSITIVE_NAME.search(key) is not None


def _split_quoted(rest: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, trailing text)`` for a value starting with a quote."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if quote == '"' and char == "\\" and index + 1 < len(rest) and rest[index + 1] in '"\\':
            chars.append(rest[index + 1])
            index += 2
            continue
        if char == quote:
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated {quote} quoted value")


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    rest = rest.rstrip()
    stripped = rest.lstrip()
    if stripped[:1] in ("'", '"'):
        value, trailing = _split_quoted(stripped, lineno)
        trailing = trailing.strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, trailing[1:]
    # Leading whitespace is kept so ``KEY= # comment`` yields an empty value.
    match = re.search(r"\s#", rest)
    if match is None:
        return stripped, ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env.example`` text into entries, in file order.

    Raises:
        ValueError: On a malformed line, an invalid or duplicate key, an
            unterminated quote or an unknown type annotation.
    """
    entries: list[EnvEntry] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {lineno}: invalid key {key!r}")
        if key in seen:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        seen.add(key)
        value, comment = _split_value(rest, lineno)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {value_type!r} for {key!r}")
        required = _OPTIONAL.search(comment) is None
        entries.append(EnvEntry(key, value, value_type, required, lineno))
    return tuple(entries)


def load_env_example(path: str | Path) -> tuple[EnvEntry, ...]:
    """Read and parse a ``.env.example`` file as UTF-8."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _type_error(value_type: str, value: str) -> str | None:
    """Return why ``value`` is not a valid ``value_type``, or ``None`` if it is."""
    if value_type == "int" and not _INT.fullmatch(value.strip()):
        return "expected an integer"
    if value_type == "bool" and value.strip().lower() not in _BOOLS:
        return "expected a boolean (true/false, 1/0, yes/no, on/off)"
    if value_type == "url":
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.netloc:
            return "expected an absolute URL with scheme and host"
    if value_type == "secret" and not value.strip():
        return "expected a non-empty secret"
    return None


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    entries: tuple[EnvEntry, ...] | list[EnvEntry], candidate: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Compare ``candidate`` with the ``.env.example`` ``entries``.

    Args:
        entries: Declarations from :func:`parse_env_example`.
        candidate: The runtime mapping to validate, e.g. ``dict(os.environ)``.

    Returns:
        Diagnostics sorted by kind (:data:`KINDS` order), then key.  Values of
        secret-annotated or sensitive-named keys are shown as :data:`MASK`.

    Raises:
        TypeError: When a candidate key or value is not a string.  The
            message names the key only, never the value.
    """
    declared = {entry.key: entry for entry in entries}
    diagnostics: list[EnvDiagnostic] = []
    for key, value in candidate.items():
        if not isinstance(key, str):
            raise TypeError(f"candidate keys must be strings, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate value for {key!r} must be a string, got {type(value).__name__}")
        entry = declared.get(key)
        if entry is None:
            shown = _display(value, is_sensitive_name(key))
            diagnostics.append(
                EnvDiagnostic(EXTRA, key, shown, f"{key}={shown} is not documented in .env.example")
            )
            continue
        reason = _type_error(entry.type, value)
        if reason is not None:
            shown = _display(value, entry.sensitive)
            diagnostics.append(
                EnvDiagnostic(TYPE_MISMATCH, key, shown, f"{key}={shown}: {reason} ({entry.type})")
            )
    for entry in entries:
        if entry.required and entry.key not in candidate:
            diagnostics.append(
                EnvDiagnostic(
                    MISSING, entry.key, None, f"{entry.key} is required by .env.example line {entry.line}"
                )
            )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line as ``kind: message``."""
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
