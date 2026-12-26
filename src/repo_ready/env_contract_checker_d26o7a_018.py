"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=VALUE``, optionally prefixed with ``export``.  Keys
  match ``[A-Za-z_][A-Za-z0-9_]*`` and must be unique.
- A value may be double-quoted (backslash escapes, ``\\n`` is a newline),
  single-quoted (literal) or bare.  A bare value ends at a ``#`` that starts
  the value or follows whitespace, so ``URL=http://host/#frag`` keeps its
  fragment.
- The inline comment after a value may carry ``type: int``, ``type: bool``,
  ``type: url``, ``type: secret`` or ``type: str`` (the default), and the
  word ``optional`` to mark a key that may be absent.  Every other key is
  required.

Malformed lines raise :class:`ValueError` naming only the line number, never
the line content.

Findings
--------
:func:`check_env_contract` reports, sorted by kind in :data:`KINDS` order and
then key name:

- ``missing_key``: a required key absent from the candidate mapping;
- ``extra_key``: a candidate key the contract does not document;
- ``type_mismatch``: a documented key whose value does not parse as its type.

Masking
-------
A key annotated ``type: secret`` or with a sensitive name (see
:func:`is_sensitive_name`) is masked as :data:`MASK` wherever its value would
appear.  ``extra_key`` and ``missing_key`` findings never carry a value, and
:class:`EnvVarSpec` keeps its example value out of ``repr``, so raw secret
values never reach diagnostic output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractReport",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Fixed-width replacement for masked values, so their length is not leaked.
MASK = "****"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_EXPORT = re.compile(r"export\s+")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?[0-9]+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")

#: Name fragments that mark a value as sensitive anywhere in the key name.
_SENSITIVE_SUBSTRINGS = ("SECRET", "PASSWORD", "PASSWD", "TOKEN", "CREDENTIAL", "PRIVATE", "APIKEY")
#: ``_``-separated name parts that mark a value as sensitive.
_SENSITIVE_PARTS = frozenset({"KEY", "PWD", "PASS", "AUTH", "DSN", "SALT", "CERT"})


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a secret (``DB_PASSWORD``, ``API_KEY``, ...)."""
    upper = name.upper()
    if any(fragment in upper for fragment in _SENSITIVE_SUBSTRINGS):
        return True
    return any(part in _SENSITIVE_PARTS for part in upper.split("_"))


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file.

    ``example`` is the documented value; it is excluded from ``repr`` so a
    secret placeholder never shows up in logs.
    """

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One result of :func:`check_env_contract`.

    ``value`` is the display form of the offending value (already masked for
    sensitive keys) for ``type_mismatch`` findings and ``None`` otherwise.
    """

    kind: str
    key: str
    message: str
    value: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "key": self.key, "message": self.message, "value": self.value}


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted findings of one contract check."""

    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        """Return one ``kind: message`` line per finding, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "findings": [finding.to_dict() for finding in self.findings]}


def _split_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Split ``rest`` (starting with a quote) into the unquoted value and the trailing text."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            escaped = rest[index + 1]
            chars.append("\n" if escaped == "n" else escaped)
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
        value, trailing = _split_quoted(rest, line_no)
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


def _annotation(comment: str, line_no: int) -> tuple[str, bool]:
    """Return ``(type, required)`` from an inline comment."""
    match = _TYPE_ANNOTATION.search(comment)
    value_type = match.group(1).lower() if match else "str"
    if value_type not in TYPES:
        raise ValueError(f"line {line_no}: unknown type {value_type!r}, expected one of {', '.join(TYPES)}")
    return value_type, _OPTIONAL.search(comment) is None


def parse_env_example(text: str) -> tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order.

    Raises:
        ValueError: On a line without ``=``, an invalid or duplicate key, an
            unterminated quote, text after a closing quote or an unknown
            type annotation.  Messages name the line number only.
    """
    specs: list[EnvVarSpec] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        export = _EXPORT.match(line)
        if export:
            line = line[export.end() :]
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if not _KEY.fullmatch(name):
            raise ValueError(f"line {line_no}: invalid key name")
        if name in seen:
            raise ValueError(f"line {line_no}: duplicate key {name!r}")
        seen.add(name)
        value, comment = _split_value(rest, line_no)
        value_type, required = _annotation(comment, line_no)
        specs.append(EnvVarSpec(name, value_type, required, line_no, value))
    return tuple(specs)


def _matches_type(value: str, value_type: str) -> bool:
    text = value.strip()
    if value_type == "int":
        return _INT.fullmatch(text) is not None
    if value_type == "bool":
        return text.lower() in _BOOL_WORDS
    if value_type == "url":
        try:
            parts = urlsplit(text)
        except ValueError:
            return False
        return bool(_URL_SCHEME.fullmatch(parts.scheme) and parts.netloc)
    return True


def check_env_contract(
    contract: str | Iterable[EnvVarSpec], env: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``env`` against ``contract``.

    Args:
        contract: ``.env.example`` text or already parsed :class:`EnvVarSpec`
            entries.
        env: The candidate mapping of key to string value.

    Returns:
        An :class:`EnvContractReport` with findings sorted by kind
        (:data:`KINDS` order) and key.

    Raises:
        TypeError: When a key or value of ``env`` is not a string.
        ValueError: When ``contract`` text cannot be parsed.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else tuple(contract)
    by_name = {spec.name: spec for spec in specs}
    findings: list[EnvFinding] = []
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("environment keys and values must be strings")
        spec = by_name.get(key)
        if spec is None:
            findings.append(EnvFinding(EXTRA_KEY, key, f"{key} is set but not documented in .env.example"))
        elif not _matches_type(value, spec.type):
            shown = MASK if spec.sensitive else repr(value)
            findings.append(
                EnvFinding(TYPE_MISMATCH, key, f"{key} must be of type {spec.type}, got {shown}", shown)
            )
    for spec in specs:
        if spec.required and spec.name not in env:
            findings.append(
                EnvFinding(MISSING_KEY, spec.name, f"{spec.name} is required (line {spec.line}) but not set")
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return EnvContractReport(tuple(findings))
