"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract text and :func:`check_env_contract` validates a candidate mapping
(for example ``os.environ``) against it, returning sorted
:class:`EnvDiagnostic` records.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=VALUE``, optionally prefixed with ``export``.  Keys must
  match ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, ``'single quoted'`` (literal) or ``"double quoted"``
  (supporting ``\\"``, ``\\\\`` and ``\\n`` escapes).  A ``#`` starts an inline
  comment after a quoted value, or after whitespace in an unquoted value.
- An inline comment may carry ``type: int|bool|url|secret`` and the word
  ``optional``.  Documented keys are required unless marked ``optional``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
whose message names the line number but never the value.

Diagnostics
-----------
Each diagnostic has a ``kind`` (one of :data:`KINDS`), the ``key``, a
``value`` display string and a ``message``.  Values of secret-annotated keys
and of keys with sensitive names (see :func:`is_sensitive_name`) are replaced
with :data:`MASK` everywhere, so raw secrets never reach the report.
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
    "TYPE_MISMATCH",
    "TYPES",
    "EnvDiagnostic",
    "EnvVarSpec",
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

#: Supported inline type annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Fixed replacement for masked values; it does not reveal the value length.
MASK = "********"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
#: ``#`` preceded by whitespace starts an inline comment in an unquoted value.
_INLINE_COMMENT = re.compile(r"\s#")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = re.compile(
    r"SECRET|TOKEN|PASSW|PWD|PRIVATE|CREDENTIAL|APIKEY|AUTH|SALT|SIGNATURE"
)
_SENSITIVE_WORDS = frozenset({"KEY", "PASS", "DSN", "COOKIE", "SESSION"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from ``.env.example``.

    ``type`` is one of :data:`TYPES` or ``None`` when unannotated; ``line`` is
    the 1-based source line.
    """

    key: str
    default: str
    type: str | None
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One problem found by :func:`check_env_contract`.

    ``value`` is the display form of the candidate value: :data:`MASK` for
    sensitive keys, ``""`` when the key is missing.
    """

    kind: str
    key: str
    value: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` looks like it holds a credential (case-insensitive)."""
    upper = key.upper()
    if _SENSITIVE_PARTS.search(upper):
        return True
    return any(word in _SENSITIVE_WORDS for word in upper.split("_"))


def _read_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Split ``rest`` (starting with a quote) into ``(value, remainder)``."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            escaped = rest[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(escaped, "\\" + escaped))
            index += 2
            continue
        if char == quote:
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated quoted value")


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    stripped = rest.strip()
    if stripped[:1] in ("'", '"'):
        value, remainder = _read_quoted(stripped, line_no)
        remainder = remainder.strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, remainder[1:]
    match = _INLINE_COMMENT.search(rest)
    if match is None:
        return stripped, ""
    return rest[: match.start()].strip(), rest[match.end() :]


def _annotation(comment: str, line_no: int) -> str | None:
    match = _TYPE_ANNOTATION.search(comment)
    if match is None:
        return None
    type_name = match.group(1).lower()
    if type_name not in TYPES:
        raise ValueError(f"line {line_no}: unknown type annotation {match.group(1)!r}")
    return type_name


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(rest, line_no)
        specs[key] = EnvVarSpec(
            key=key,
            default=value,
            type=_annotation(comment, line_no),
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
        )
    return specs


def _matches_type(value: str, type_name: str | None) -> bool:
    if type_name == "int":
        return _INT.fullmatch(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOL_WORDS
    if type_name == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    specs: Mapping[str, EnvVarSpec],
    env: Mapping[str, str],
    allow_extra: Iterable[str] = (),
) -> list[EnvDiagnostic]:
    """Validate ``env`` against ``specs`` from :func:`parse_env_example`.

    Reports required keys absent from ``env`` (:data:`MISSING`), keys in
    ``env`` that the contract does not document and that are not listed in
    ``allow_extra`` (:data:`EXTRA`), and values that do not match their type
    annotation (:data:`TYPE_MISMATCH`).  Diagnostics are sorted by kind in
    :data:`KINDS` order, then key.
    """
    allowed = set(allow_extra)
    diagnostics: list[EnvDiagnostic] = []
    for key, spec in specs.items():
        if key not in env:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING, key, "", f"required key {key!r} is not set")
                )
            continue
        value = env[key]
        if not _matches_type(value, spec.type):
            shown = _display(value, spec.sensitive)
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH,
                    key,
                    shown,
                    f"key {key!r} expects type {spec.type} but got {shown}",
                )
            )
    for key in env:
        if key in specs or key in allowed:
            continue
        shown = _display(env[key], is_sensitive_name(key))
        diagnostics.append(
            EnvDiagnostic(
                EXTRA,
                key,
                shown,
                f"key {key!r} is not documented in .env.example (value {shown})",
            )
        )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: Iterable[EnvDiagnostic]) -> str:
    """Render diagnostics one per line; values are already masked."""
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
