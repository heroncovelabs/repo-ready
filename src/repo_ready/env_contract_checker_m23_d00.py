"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: nothing is read from ``os.environ``
implicitly and every report is sorted.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
single-quoted (taken literally) or double-quoted (``\\n``, ``\\t``, ``\\"``
and ``\\\\`` escapes are decoded).  A bare value ends at a leading ``#`` or the
first ``#`` that follows whitespace (quote a value that starts with ``#``); a
quoted value may be followed by such a comment only.

An inline comment may carry annotations::

    PORT=8000            # type: int
    DEBUG=false          # type: bool, optional
    DATABASE_URL=        # type: url
    API_TOKEN=           # type: secret

``type:`` is one of :data:`TYPES` (``str`` when absent).  Every documented key
is required unless its comment contains the word ``optional``.  Malformed
lines raise :class:`ValueError` naming the line number but never its value.

Validation
----------
:func:`check_env_contract` compares a candidate mapping with the parsed
contract and reports :class:`EnvDiagnostic` items of kind ``missing_key``
(a required key is absent), ``extra_key`` (a key the contract does not
document) and ``type_mismatch`` (a value does not parse as its declared type).

Masking
-------
Values of ``secret``-typed keys and of keys whose name looks sensitive (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` in every diagnostic.
Undocumented keys never have their value reported at all.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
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

#: Supported value types for ``# type:`` annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement for every masked value; fixed so the length never leaks.
MASK = "********"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?[0-9]+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}
#: Name segments that mark a key as sensitive regardless of its annotation.
_SENSITIVE_SEGMENTS = frozenset(
    {
        "AUTH",
        "CERT",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "SIGNATURE",
        "TOKEN",
    }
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
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One problem found by :func:`check_env_contract`.

    ``line`` is the ``.env.example`` line documenting ``key``, or ``0`` for an
    undocumented key.  ``message`` never contains a raw sensitive value.
    """

    kind: str
    key: str
    line: int
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted diagnostics of one contract check."""

    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        """Return one ``kind: message`` line per diagnostic, or ``OK``."""
        if self.ok:
            return "OK"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.diagnostics)


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` has a ``_``-separated segment such as ``TOKEN`` or ``PASSWORD``."""
    return any(segment in _SENSITIVE_SEGMENTS for segment in key.upper().split("_"))


def mask_value(entry: EnvEntry | None, value: str) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when it must stay hidden.

    Values of undocumented keys (``entry`` is ``None``) are always masked.
    """
    if entry is None or entry.sensitive:
        return MASK
    return repr(value)


def _parse_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Split a quoted value from ``rest``; return ``(value, trailing text)``."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            following = rest[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == quote:
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated quoted value")


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        value, trailing = _parse_quoted(rest, line_no)
        trailing = trailing.strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, trailing[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises:
        ValueError: On a line without ``=``, an invalid key, a duplicate key,
            an unterminated quote or an unknown ``type:`` annotation.
    """
    entries: dict[str, EnvEntry] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: invalid key {key!r}")
        if key in entries:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(rest, line_no)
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


def _type_error(value_type: str, value: str) -> str | None:
    """Return why ``value`` is not a valid ``value_type``, or ``None`` when it is."""
    if value_type == "int" and not _INT.fullmatch(value.strip()):
        return "expected an integer"
    if value_type == "bool" and value.strip().lower() not in _BOOL_WORDS:
        return "expected a boolean (true/false, 1/0, yes/no, on/off)"
    if value_type == "url":
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.netloc:
            return "expected a URL with a scheme and host"
    if value_type == "secret" and not value:
        return "expected a non-empty secret"
    return None


def check_env_contract(
    contract: Mapping[str, EnvEntry] | str, candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` against ``contract``.

    Args:
        contract: Entries from :func:`parse_env_example`, or ``.env.example``
            text to parse.
        candidate: The runtime environment to check, e.g. ``dict(os.environ)``.

    Returns:
        An :class:`EnvContractReport` sorted by kind (:data:`KINDS` order),
        then key.

    Raises:
        TypeError: When a candidate key or value is not a string.
    """
    entries = parse_env_example(contract) if isinstance(contract, str) else contract
    diagnostics: list[EnvDiagnostic] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
        entry = entries.get(key)
        if entry is None:
            diagnostics.append(
                EnvDiagnostic(EXTRA_KEY, key, 0, f"{key} is not documented in .env.example")
            )
            continue
        reason = _type_error(entry.type, value)
        if reason is not None:
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH,
                    key,
                    entry.line,
                    f"{key} (line {entry.line}, type {entry.type}): {reason}, "
                    f"got {mask_value(entry, value)}",
                )
            )
    for key, entry in entries.items():
        if entry.required and key not in candidate:
            diagnostics.append(
                EnvDiagnostic(
                    MISSING_KEY,
                    key,
                    entry.line,
                    f"{key} (line {entry.line}, type {entry.type}) is required but missing",
                )
            )
    diagnostics.sort(key=lambda item: (_KIND_ORDER[item.kind], item.key))
    return EnvContractReport(tuple(diagnostics))
