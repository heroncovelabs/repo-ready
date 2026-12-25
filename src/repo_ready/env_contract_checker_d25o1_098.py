"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvEntry` declarations and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning a :class:`ContractReport` whose
diagnostics are sorted by kind and key.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=VALUE``, optionally prefixed with ``export``.
- ``VALUE`` may be single-quoted (literal), double-quoted (``\\"``, ``\\\\``
  and ``\\n`` escapes are honoured) or unquoted.  A ``#`` inside quotes is part
  of the value; an unquoted value ends at a ``#`` preceded by whitespace.
- The trailing comment may carry annotations: ``type: <type>`` with one of
  :data:`TYPES` (default ``str``) and the word ``optional``.  Keys are
  required unless marked ``optional``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number only, never the value.

Masking
-------
A value is sensitive when its key is annotated ``type: secret`` or its name
contains a sensitive word (see :data:`SENSITIVE_WORDS`) such as ``PASSWORD``,
``TOKEN`` or ``API_KEY``.  Sensitive values are rendered as :data:`MASK` in
every diagnostic message, ``value`` field and formatted report, so their raw
text never appears.  Values of undocumented keys are never rendered at all.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "SENSITIVE_WORDS",
    "TYPES",
    "TYPE_MISMATCH",
    "ContractReport",
    "Diagnostic",
    "EnvEntry",
    "check_env_contract",
    "is_sensitive",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Value types accepted in ``# type:`` annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every sensitive value.
MASK = "******"

#: Underscore-separated name parts that mark a key as sensitive.
SENSITIVE_WORDS = frozenset(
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

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_ANNOTATION = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?[0-9]+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {"n": "\n", '"': '"', "\\": "\\"}


@dataclass(frozen=True)
class EnvEntry:
    """One declaration of a ``.env.example`` file.

    ``example`` is the documented value; it is excluded from ``repr`` so a
    secret example never leaks through logging of the entry itself.
    """

    key: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive(self.key)


@dataclass(frozen=True)
class Diagnostic:
    """One problem found by :func:`check_env_contract`.

    ``value`` is the display form of the offending value: :data:`MASK` for a
    sensitive key, the ``repr`` of the value otherwise, and ``""`` when no
    value is shown (missing and extra keys).
    """

    kind: str
    key: str
    message: str
    value: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ContractReport:
    """Sorted diagnostics of one contract check."""

    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def by_kind(self, kind: str) -> tuple[Diagnostic, ...]:
        return tuple(item for item in self.diagnostics if item.kind == kind)

    def format(self) -> str:
        """Return one ``kind: message`` line per diagnostic, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.diagnostics)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "diagnostics": [item.to_dict() for item in self.diagnostics]}


def is_sensitive(key: str) -> bool:
    """Whether ``key`` names a value that must be masked."""
    parts = key.upper().split("_")
    return any(part in SENSITIVE_WORDS for part in parts)


def _parse_double_quoted(text: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, rest)`` for ``text`` starting after an opening ``"``."""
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


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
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
    """Parse ``.env.example`` text into entries in file order.

    Raises:
        ValueError: On a line without ``=``, an invalid key, an unterminated
            quote, an unknown ``type:`` annotation or a duplicate key.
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
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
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
                type=value_type,
                required=_OPTIONAL_ANNOTATION.search(comment) is None,
                line=line_no,
                example=value,
            )
        )
    return entries


def _type_error(value_type: str, value: str) -> str | None:
    """Return why ``value`` is not a valid ``value_type``, or ``None``."""
    if value_type == "int":
        return None if _INT.fullmatch(value.strip()) else "expected an integer"
    if value_type == "bool":
        return None if value.strip().lower() in _BOOLS else "expected a boolean"
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return "expected a URL"
        return None if parts.scheme and parts.netloc else "expected a URL"
    if value_type == "secret":
        return None if value else "expected a non-empty secret"
    return None


def check_env_contract(
    contract: str | Iterable[EnvEntry],
    env: Mapping[str, str],
    *,
    allow_extra: Iterable[str] = (),
) -> ContractReport:
    """Validate ``env`` against a ``.env.example`` contract.

    Args:
        contract: ``.env.example`` text or entries from :func:`parse_env_example`.
        env: The candidate mapping, for example ``os.environ``.
        allow_extra: Undocumented keys that are tolerated (for example
            ``PATH`` when checking ``os.environ``).

    Returns:
        A :class:`ContractReport` listing missing required keys, extra
        undocumented keys and type mismatches, sorted by kind then key.
    """
    entries = parse_env_example(contract) if isinstance(contract, str) else list(contract)
    documented = {entry.key: entry for entry in entries}
    tolerated = set(allow_extra)
    diagnostics: list[Diagnostic] = []
    for entry in entries:
        if entry.key not in env:
            if entry.required:
                diagnostics.append(
                    Diagnostic(MISSING_KEY, entry.key, f"required key {entry.key} is not set")
                )
            continue
        value = env[entry.key]
        reason = _type_error(entry.type, value)
        if reason is None:
            continue
        shown = MASK if entry.sensitive else repr(value)
        diagnostics.append(
            Diagnostic(
                TYPE_MISMATCH,
                entry.key,
                f"{entry.key} has value {shown}: {reason} ({entry.type})",
                shown,
            )
        )
    for key in env:
        if key not in documented and key not in tolerated:
            diagnostics.append(
                Diagnostic(EXTRA_KEY, key, f"key {key} is not documented in .env.example")
            )
    diagnostics.sort(key=lambda item: (_KIND_ORDER[item.kind], item.key))
    return ContractReport(tuple(diagnostics))
