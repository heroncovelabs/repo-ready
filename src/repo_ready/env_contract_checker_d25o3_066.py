"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always yield the same
diagnostics in the same order.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=VALUE``, optionally prefixed with ``export``.  Keys
  match ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes).  An
  unquoted value ends at a ``#`` that starts the value or follows whitespace.
- A trailing comment may carry a type annotation, ``# type: int``, with one of
  :data:`TYPES`.  A ``?`` suffix (``# type: url?``) marks the key optional;
  every other key is required.  Unannotated keys have type ``str``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number; the offending text is never echoed, since it may hold
a secret.

Validation
----------
:func:`check_env_contract` reports, sorted by kind in :data:`KINDS` order and
then key:

- ``missing_key``: a required key absent from the candidate mapping;
- ``extra_key``: a candidate key the contract does not document;
- ``type_mismatch``: a value that does not parse as the declared type.

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name looks
sensitive (see :func:`is_sensitive_name`).  Sensitive values are replaced by
:data:`MASK` in every diagnostic field and message, so raw values never appear.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractReport",
    "EnvDiagnostic",
    "EnvEntry",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported type annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every sensitive value; fixed so it leaks no length.
MASK = "****"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENTRY = re.compile(r"(?:export\s+)?([^=\s]+)\s*=\s*(.*)")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)(\?)?")
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|CREDENTIAL|PRIVATE|API_?KEY|ACCESS_?KEY"
    r"|AUTH|SESSION|COOKIE|SALT|SIGNATURE|(?:^|_)PWD(?:_|$)|(?:^|_)DSN(?:_|$)"
)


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
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One problem found by :func:`check_env_contract`.

    ``value`` is the offending value as displayed: :data:`MASK` for a
    sensitive key, ``""`` for a missing key.
    """

    kind: str
    key: str
    value: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """The sorted diagnostics of one contract check."""

    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def to_text(self) -> str:
        """One ``kind: message`` line per diagnostic."""
        return "\n".join(f"{item.kind}: {item.message}" for item in self.diagnostics)


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` names a value that should never be shown, e.g. ``DB_PASSWORD``."""
    return bool(_SENSITIVE_NAME.search(key.upper()))


def mask_value(key: str, value: str, sensitive: bool = False) -> str:
    """Return ``value`` for display: :data:`MASK` when sensitive, else its ``repr``."""
    if sensitive or is_sensitive_name(key):
        return MASK
    return repr(value)


def _parse_double_quoted(text: str, line_no: int) -> tuple[str, str]:
    """Parse ``text`` after an opening ``"``; return ``(value, rest)``."""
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


def _parse_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    if raw.startswith('"'):
        value, rest = _parse_double_quoted(raw[1:], line_no)
    elif raw.startswith("'"):
        close = raw.find("'", 1)
        if close < 0:
            raise ValueError(f"line {line_no}: unterminated single-quoted value")
        value, rest = raw[1:close], raw[close + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", raw)
        if match is None:
            return raw.strip(), ""
        return raw[: match.start()].strip(), raw[match.end() :]
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value")
    return value, rest[1:]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, invalid key, unknown type annotation
            or duplicate key.
    """
    entries: dict[str, EnvEntry] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ENTRY.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        key, raw_value = match.groups()
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: invalid key {key!r}")
        if key in entries:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _parse_value(raw_value, line_no)
        value_type, required = "str", True
        annotation = _TYPE_ANNOTATION.search(comment)
        if annotation is not None:
            value_type = annotation.group(1).lower()
            if value_type not in TYPES:
                raise ValueError(f"line {line_no}: unknown type {annotation.group(1)!r} for {key!r}")
            required = annotation.group(2) is None
        entries[key] = EnvEntry(key, value, value_type, required, line_no)
    return entries


def _type_error(value_type: str, value: str) -> str | None:
    """Return why ``value`` is not a valid ``value_type``, or ``None`` if it is."""
    if value_type == "int" and not _INT.fullmatch(value.strip()):
        return "expected an integer"
    if value_type == "bool" and value.strip().lower() not in _BOOLS:
        return "expected a boolean (" + "/".join(sorted(_BOOLS)) + ")"
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return "expected a URL with scheme and host"
        if not parts.scheme or not parts.netloc:
            return "expected a URL with scheme and host"
    if value_type == "secret" and not value:
        return "expected a non-empty secret"
    return None


def check_env_contract(
    example: str | Mapping[str, EnvEntry],
    env: Mapping[str, str],
    allowed_extra: Iterable[str] = (),
) -> EnvContractReport:
    """Validate the candidate ``env`` mapping against a ``.env.example`` contract.

    Args:
        example: ``.env.example`` text or entries from :func:`parse_env_example`.
        env: The candidate mapping, e.g. ``os.environ`` or a parsed ``.env``.
        allowed_extra: Undocumented keys that are not reported as extra, such
            as ``PATH`` or ``HOME`` when checking ``os.environ``.

    Returns:
        An :class:`EnvContractReport` whose diagnostics are sorted by kind and
        key, with every sensitive value masked.
    """
    entries = parse_env_example(example) if isinstance(example, str) else dict(example)
    allowed = set(allowed_extra)
    diagnostics: list[EnvDiagnostic] = []
    for key, entry in entries.items():
        if key not in env:
            if entry.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING_KEY, key, "", f"{key} is required but not set")
                )
            continue
        value = env[key]
        if not value and not entry.required:
            continue
        reason = _type_error(entry.type, value)
        if reason is not None:
            shown = mask_value(key, value, entry.sensitive)
            diagnostics.append(
                EnvDiagnostic(TYPE_MISMATCH, key, shown, f"{key}={shown}: {reason} ({entry.type})")
            )
    for key in env:
        if key in entries or key in allowed:
            continue
        shown = mask_value(key, env[key])
        diagnostics.append(
            EnvDiagnostic(EXTRA_KEY, key, shown, f"{key}={shown} is not documented in .env.example")
        )
    diagnostics.sort(key=lambda item: (_KIND_ORDER[item.kind], item.key))
    return EnvContractReport(tuple(diagnostics))
