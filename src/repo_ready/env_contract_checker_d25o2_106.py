"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads a
``.env.example`` text into :class:`EnvVarSpec` entries and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning sorted :class:`EnvFinding` diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=VALUE`` with an optional ``export`` prefix.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be single- or double-quoted; a ``#`` inside quotes is part of the
  value.  Double-quoted values understand ``\\"``, ``\\\\`` and ``\\n``.
  Unquoted values end at an inline comment (``#`` preceded by whitespace).
- An inline comment may annotate the type with ``# type: NAME`` where ``NAME``
  is one of :data:`TYPES` (``str`` when omitted).  The word ``optional`` in the
  inline comment marks the key as not required.

Malformed lines raise :class:`ValueError` naming the line number only, never
the line content.

Masking
-------
Values of keys annotated ``secret`` or whose name looks sensitive (see
:func:`is_sensitive_key`) are replaced by :data:`MASK` in every diagnostic, so
raw values never appear in messages, reports or reprs.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_report",
    "is_sensitive_key",
    "mask_value",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported type annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every masked value; constant so lengths never leak.
MASK = "****"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH|SALT",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTED_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file.

    ``default`` is the example value; it is excluded from ``repr`` so a secret
    placeholder never leaks through logging of the spec.
    """

    name: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)
    line: int = 0

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked."""
        return self.type == "secret" or is_sensitive_key(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One diagnostic of :func:`check_env_contract`; ``message`` is pre-masked."""

    kind: str
    key: str
    message: str


def is_sensitive_key(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``DB_PASSWORD``, ``API_KEY``...)."""
    return bool(_SENSITIVE_NAME.search(name))


def mask_value(name: str, value: str, spec: EnvVarSpec | None = None) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when it must be hidden."""
    if (spec is not None and spec.sensitive) or is_sensitive_key(name):
        return MASK
    return repr(value)


def _parse_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Split a quoted value from ``rest``; return ``(value, trailing_text)``."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            escaped = rest[index + 1]
            chars.append(_DOUBLE_QUOTED_ESCAPES.get(escaped, "\\" + escaped))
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
        value, trailing = _parse_quoted(stripped, line_no)
        trailing = trailing.strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, trailing[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return stripped, ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a line without ``=``, an invalid or duplicate key, an
            unterminated or trailing-garbage quoted value, or an unknown type.
    """
    specs: dict[str, EnvVarSpec] = {}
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
            raise ValueError(f"line {line_no}: invalid key name")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(rest, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        type_name = type_match.group(1).lower() if type_match else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {type_name!r} for {key!r}")
        specs[key] = EnvVarSpec(
            name=key,
            type=type_name,
            required=not _OPTIONAL.search(comment),
            default=value,
            line=line_no,
        )
    return specs


def _matches_type(type_name: str, value: str) -> bool:
    if type_name == "int":
        return bool(_INT.fullmatch(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOLS
    if type_name == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return bool(value)
    return True


def check_env_contract(
    example: str | Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> list[EnvFinding]:
    """Validate ``candidate`` against a ``.env.example`` contract.

    Args:
        example: ``.env.example`` text or the result of :func:`parse_env_example`.
        candidate: The runtime mapping to check, such as ``os.environ``.

    Returns:
        Findings sorted by kind (:data:`MISSING`, :data:`EXTRA`,
        :data:`TYPE_MISMATCH`) then key.  An empty list means the candidate
        satisfies the contract.  Messages mask sensitive values.

    Raises:
        TypeError: When a candidate key or value is not a string.
    """
    specs = parse_env_example(example) if isinstance(example, str) else example
    findings: list[EnvFinding] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
        spec = specs.get(key)
        if spec is None:
            findings.append(EnvFinding(EXTRA, key, f"{key} is set but not documented in .env.example"))
        elif not _matches_type(spec.type, value):
            shown = mask_value(key, value, spec)
            findings.append(
                EnvFinding(TYPE_MISMATCH, key, f"{key} expected {spec.type}, got {shown}")
            )
    for key, spec in specs.items():
        if spec.required and key not in candidate:
            findings.append(EnvFinding(MISSING, key, f"{key} is required but not set"))
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_report(findings: list[EnvFinding]) -> str:
    """Render findings as ``kind: message`` lines, or ``OK`` when there are none."""
    if not findings:
        return "OK"
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
