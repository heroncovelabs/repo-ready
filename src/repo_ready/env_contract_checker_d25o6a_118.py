"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvEntry` records and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning a sorted list of :class:`EnvDiagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=value``, optionally prefixed with ``export``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (backslash escapes such as ``\\"`` and ``\\n`` apply).
- An inline comment follows the value after whitespace and ``#``.  It may carry
  a type annotation, ``# type: int``, where the type is one of :data:`TYPES`,
  and the word ``optional`` to mark a key that may be absent at runtime.
  Every other documented key is required.

Diagnostics
-----------
Each diagnostic has a ``kind`` (one of :data:`KINDS`), the ``key`` and a
``message``.  Values of keys annotated ``secret`` or with a sensitive name
(see :func:`is_sensitive_name`) are replaced by :data:`MASK` before they enter
any diagnostic, so raw secret values never appear in the output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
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
    "mask_value",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported ``# type:`` annotations; ``str`` is the default for unannotated keys.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every masked value; it does not reveal the length.
MASK = "********"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSW(?:OR)?D|TOKEN|CREDENTIAL|PRIVATE|API_?KEY|ACCESS_?KEY|AUTH|SIGNING_?KEY",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "$": "$"}


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file."""

    key: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` never holds a raw sensitive value."""

    kind: str
    key: str
    message: str


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` looks like it names a secret (password, token, API key, ...)."""
    return _SENSITIVE_NAME.search(key) is not None


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when ``sensitive``."""
    return MASK if sensitive else repr(value)


def _parse_double_quoted(body: str, line_no: int) -> tuple[str, str]:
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
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _parse_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        if raw[0] == "'":
            close = raw.find("'", 1)
            if close < 0:
                raise ValueError(f"line {line_no}: unterminated single-quoted value")
            value, rest = raw[1:close], raw[close + 1 :]
        else:
            value, rest = _parse_double_quoted(raw[1:], line_no)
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
    """Parse ``.env.example`` text into entries keyed by variable name.

    Raises:
        ValueError: On a line without ``=``, an invalid or duplicate key, an
            unterminated quote, text after a closing quote, or an unknown type.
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
            raise ValueError(f"line {line_no}: expected KEY=value")
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: invalid key {key!r}")
        if key in entries:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _parse_value(raw_value, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for {key!r}")
        entries[key] = EnvEntry(
            key=key,
            default=value,
            type=value_type,
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
        )
    return entries


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return value != ""
    return True


def check_env_contract(
    entries: Mapping[str, EnvEntry], candidate: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Compare ``candidate`` with the documented ``entries``.

    Reports required keys absent from ``candidate`` (:data:`MISSING`), keys in
    ``candidate`` that are not documented (:data:`EXTRA`) and values that do
    not match their annotated type (:data:`TYPE_MISMATCH`).  Results are sorted
    by kind in :data:`KINDS` order, then key.

    Raises:
        TypeError: When a candidate value is not a string.
    """
    diagnostics: list[EnvDiagnostic] = []
    for key, entry in entries.items():
        if key not in candidate:
            if entry.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING, key, f"required key {key!r} is not set")
                )
            continue
        value = candidate[key]
        if not isinstance(value, str):
            raise TypeError(f"value of {key!r} must be a string, got {type(value).__name__}")
        if not _matches_type(value, entry.type):
            shown = mask_value(value, entry.sensitive)
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH, key, f"key {key!r} expects type {entry.type}, got {shown}"
                )
            )
    for key in candidate:
        if key not in entries:
            shown = mask_value(str(candidate[key]), is_sensitive_name(key))
            diagnostics.append(
                EnvDiagnostic(EXTRA, key, f"key {key!r} is not documented (value {shown})")
            )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line as ``kind: message``."""
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
