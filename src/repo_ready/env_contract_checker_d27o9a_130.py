"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping against them,
returning sorted :class:`EnvFinding` diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=VALUE``, optionally prefixed with ``export``.
- ``VALUE`` may be unquoted, ``'single quoted'`` or ``"double quoted"``; an
  unquoted value ends at the first `` #`` that starts an inline comment.
- An inline comment may carry a type annotation, ``# type: int``, where the
  type is one of :data:`TYPES` (default ``str``), and the word ``optional``,
  e.g. ``# type: int, optional``.  Every key is required unless marked
  optional.

Diagnostics
-----------
Findings have a ``kind`` from :data:`KINDS` (``missing``, ``extra`` or
``type_mismatch``), the ``key`` and a ``message``.  Values only appear in
type-mismatch messages, and the value of any key annotated ``secret`` or with
a sensitive-looking name (see :func:`is_sensitive_key`) is always replaced by
:data:`MASK`, so raw secret values never reach diagnostic output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPE_MISMATCH",
    "TYPES",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive_key",
    "load_env_example",
    "mask_value",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types for ``# type:`` annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Fixed-width replacement for masked values, so length is not leaked either.
MASK = "******"

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENTRY_RE = re.compile(r"^(?:export\s+)?([^=\s]+)\s*=\s*(.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_WORDS = frozenset(
    {
        "APIKEY",
        "AUTH",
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
        "SECRETS",
        "TOKEN",
    }
)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file.

    ``example`` is the documented value; it is left out of ``repr`` so specs
    can be logged without exposing it.
    """

    key: str
    type: str = "str"
    required: bool = True
    example: str = field(default="", repr=False)
    line: int = 0

    @property
    def sensitive(self) -> bool:
        """Whether values of this variable must be masked."""
        return self.type == "secret" or is_sensitive_key(self.key)


@dataclass(frozen=True)
class EnvFinding:
    """One diagnostic from :func:`check_env_contract`; never holds raw secrets."""

    kind: str
    key: str
    message: str


def is_sensitive_key(key: str) -> bool:
    """Whether ``key`` looks like it names a secret (``DB_PASSWORD``, ``API_TOKEN``...)."""
    return any(word in _SENSITIVE_WORDS for word in key.upper().split("_"))


def mask_value(key: str, value: str, *, secret: bool = False) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when it must be hidden."""
    if secret or is_sensitive_key(key):
        return MASK
    return repr(value)


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end < 0:
            raise ValueError(f"line {line_no}: unterminated {quote} quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return raw[1:end], rest[1:].strip()
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :].strip()


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name, in file order.

    Raises:
        ValueError: On a malformed line, an invalid or duplicate key, an
            unterminated quote, or an unknown ``# type:`` annotation.  Messages
            cite the line number, never the value.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ENTRY_RE.match(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        key, raw = match.groups()
        if not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {line_no}: invalid variable name {key!r}")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate variable {key!r}")
        value, comment = _split_value(raw, line_no)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for {key!r}")
        specs[key] = EnvVarSpec(
            key=key,
            type=value_type,
            required=_OPTIONAL_RE.search(comment) is None,
            example=value,
            line=line_no,
        )
    return specs


def load_env_example(path: str | Path) -> dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file as UTF-8."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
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
    contract: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[EnvFinding]:
    """Validate ``env`` against ``contract`` (as returned by :func:`parse_env_example`).

    Reports required keys absent from ``env`` (``missing``), keys of ``env``
    the contract does not document (``extra``) and present values that do not
    parse as their annotated type (``type_mismatch``).  Findings are sorted by
    kind in :data:`KINDS` order, then key.
    """
    findings: list[EnvFinding] = []
    for key, spec in contract.items():
        if key not in env:
            if spec.required:
                findings.append(EnvFinding(MISSING, key, f"required variable {key!r} is not set"))
            continue
        value = env[key]
        if not _matches_type(value, spec.type):
            shown = mask_value(key, value, secret=spec.sensitive)
            findings.append(
                EnvFinding(
                    TYPE_MISMATCH,
                    key,
                    f"variable {key!r} expected type {spec.type}, got {shown}",
                )
            )
    for key in env:
        if key not in contract:
            findings.append(
                EnvFinding(EXTRA, key, f"variable {key!r} is not documented in .env.example")
            )
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings as one ``kind: message`` line each, or ``OK`` when empty."""
    if not findings:
        return "OK"
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
