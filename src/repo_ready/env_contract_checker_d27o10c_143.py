"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract and :func:`check_env_contract` compares a candidate mapping (for
example ``os.environ``) with it, returning sorted :class:`EnvFinding` objects.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=value`` with an optional leading ``export``.
- Values may be wrapped in single or double quotes; a ``#`` inside quotes is
  part of the value, and ``\\"``/``\\'``/``\\\\`` escape the quote and the
  backslash.  An unquoted value ends at the first `` #`` (a ``#`` preceded by
  whitespace or opening the value).
- A trailing comment may annotate the entry: ``# type: int``, ``bool``,
  ``url``, ``secret`` or ``str`` (the default).  The word ``optional`` in the
  same comment marks the key as not required, e.g. ``# type: int, optional``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number only, never the line's value.

Findings and masking
--------------------
Findings have ``kind`` (one of :data:`KINDS`), ``key``, ``value`` and
``message``.  ``value`` is the display form of the candidate value: it is
:data:`MASK` when the key is annotated ``secret`` or its name looks sensitive
(see :func:`is_sensitive_name`), so raw secret values never reach ``value``,
``message``, ``repr`` or :func:`format_findings` output.  Findings are sorted
by kind in :data:`KINDS` order, then key.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPE_MISMATCH",
    "TYPES",
    "UNDOCUMENTED_KEY",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
UNDOCUMENTED_KEY = "undocumented_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, UNDOCUMENTED_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every sensitive value.
MASK = "****"

_ENTRY = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s?(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_NAME = re.compile(
    r"SECRET|TOKEN|PASSWORD|PASSWD|PWD|PASSPHRASE|CREDENTIAL|PRIVATE|AUTH|SIGNING|(?:^|_)KEY(?:_|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from ``.env.example``."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = ""
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One result of :func:`check_env_contract`; ``value`` is already masked."""

    kind: str
    key: str
    value: str | None
    message: str


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``*_TOKEN``, ``DB_PASSWORD``, ...)."""
    return _SENSITIVE_NAME.search(name) is not None


def _parse_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Split a quoted value from ``rest``; return ``(value, trailing_text)``."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == "\\" and index + 1 < len(rest) and rest[index + 1] in (quote, "\\"):
            chars.append(rest[index + 1])
            index += 2
            continue
        if char == quote:
            return "".join(chars), rest[index + 1 :].strip()
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated quoted value")


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        value, trailing = _parse_quoted(rest, line_no)
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, trailing[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENTRY.match(line)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=value")
        name = match.group(1)
        if name in specs:
            raise ValueError(f"line {line_no}: duplicate key {name!r}")
        value, comment = _split_value(match.group(2), line_no)
        annotation = _TYPE_ANNOTATION.search(comment)
        value_type = annotation.group(1).lower() if annotation else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for key {name!r}")
        specs[name] = EnvVarSpec(
            name=name,
            type=value_type,
            required=_OPTIONAL.search(comment) is None,
            default=value,
            line=line_no,
        )
    return specs


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.match(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    spec: Mapping[str, EnvVarSpec] | str, candidate: Mapping[str, str]
) -> list[EnvFinding]:
    """Compare ``candidate`` with ``spec`` (parsed specs or ``.env.example`` text).

    Reports required keys absent from ``candidate``, candidate keys the
    contract does not document, and values that do not match their annotated
    type.  Sensitive values are replaced by :data:`MASK`.

    Raises:
        TypeError: When a candidate key or value is not a string.
    """
    specs = parse_env_example(spec) if isinstance(spec, str) else spec
    findings: list[EnvFinding] = []
    for name, value in candidate.items():
        if not isinstance(name, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
        entry = specs.get(name)
        if entry is None:
            shown = _display(value, is_sensitive_name(name))
            findings.append(
                EnvFinding(
                    UNDOCUMENTED_KEY,
                    name,
                    shown,
                    f"{name} = {shown} is not documented in .env.example",
                )
            )
        elif not _matches_type(value, entry.type):
            shown = _display(value, entry.sensitive)
            findings.append(
                EnvFinding(
                    TYPE_MISMATCH,
                    name,
                    shown,
                    f"{name} = {shown} is not a valid {entry.type}",
                )
            )
    for name, entry in specs.items():
        if entry.required and name not in candidate:
            findings.append(
                EnvFinding(MISSING_KEY, name, None, f"{name} is required but not set")
            )
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings one per line as ``kind: message``; empty string when clean."""
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
