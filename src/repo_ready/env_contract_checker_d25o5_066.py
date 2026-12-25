"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvEntry` declarations, and
:func:`check_env_contract` validates a candidate mapping (``os.environ`` by
default) against them, returning sorted :class:`EnvFinding` diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each declaration is ``KEY=value``, optionally prefixed with ``export``.
- Values may be double- or single-quoted; a ``#`` inside quotes is literal.
  Unquoted values end at the first ``#`` preceded by whitespace.
- A trailing comment may carry a type annotation ``# type: int|bool|url|secret``
  (``str`` is accepted as the explicit default).  The word ``optional`` in the
  trailing comment marks the key as not required, e.g.
  ``# type: int, optional``.

Diagnostics
-----------
Findings are ``missing`` (a required key is absent), ``extra`` (the candidate
has a key the contract does not document) and ``type_mismatch`` (a value does
not parse as its annotated type).  Any value whose key is annotated ``secret``
or has a sensitive name (``PASSWORD``, ``TOKEN``, ``API_KEY``...) is replaced
by :data:`MASK` in every message, so raw secrets never reach the output.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvEntry",
    "EnvFinding",
    "check_env_contract",
    "format_report",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported annotation types.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Fixed-width replacement for sensitive values, so their length is not leaked either.
MASK = "****"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSW(?:OR)?D|PWD|TOKEN|CREDENTIAL|AUTH|PRIVATE_?KEY|API_?KEY|ACCESS_?KEY",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvEntry:
    """One ``KEY=value`` declaration from a ``.env.example`` file.

    ``default`` is kept out of ``repr`` because it may be a sample secret.
    """

    key: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvFinding:
    """One diagnostic from :func:`check_env_contract`; ``message`` is already masked."""

    kind: str
    key: str
    message: str


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` looks like it names a credential."""
    return _SENSITIVE_NAME.search(key) is not None


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when ``sensitive``."""
    return MASK if sensitive else repr(value)


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, trailing_comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        close = raw.find(quote, 1)
        if close < 0:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        rest = raw[close + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return raw[1:close], rest[1:].strip()
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.end() :].strip()


def parse_env_example(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env.example`` text into declarations, in file order.

    Raises:
        ValueError: On a malformed line, an invalid or duplicate key, or an
            unknown type annotation.  Messages cite the line number and key
            only, never the value.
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
        if not sep or not _KEY.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=value")
        if key in seen:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        seen.add(key)
        value, comment = _split_value(raw_value, line_no)
        type_name = "str"
        annotation = _TYPE_ANNOTATION.search(comment)
        if annotation is not None:
            type_name = annotation.group(1).lower()
            if type_name not in TYPES:
                raise ValueError(f"line {line_no}: unknown type {type_name!r} for {key!r}")
        entries.append(
            EnvEntry(
                key=key,
                type=type_name,
                required=_OPTIONAL.search(comment) is None,
                line=line_no,
                default=value,
            )
        )
    return tuple(entries)


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return _INT.fullmatch(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOLS
    if type_name == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def check_env_contract(
    entries: Iterable[EnvEntry],
    environ: Mapping[str, str] | None = None,
    *,
    report_extra: bool = True,
) -> list[EnvFinding]:
    """Validate ``environ`` (default ``os.environ``) against ``entries``.

    Set ``report_extra=False`` when checking a full process environment, where
    unrelated variables such as ``PATH`` are expected.  Findings are sorted by
    kind (:data:`KINDS` order) and key, so the result never depends on mapping
    order.

    Raises:
        TypeError: When a candidate value is not a string.
    """
    candidate = os.environ if environ is None else environ
    contract = {entry.key: entry for entry in entries}
    findings: list[EnvFinding] = []
    for key, entry in contract.items():
        if key not in candidate:
            if entry.required:
                findings.append(EnvFinding(MISSING, key, f"{key}: required key is missing"))
            continue
        value = candidate[key]
        if not isinstance(value, str):
            raise TypeError(f"value for {key!r} must be a string, got {type(value).__name__}")
        if not _matches_type(value, entry.type):
            shown = mask_value(value, entry.sensitive)
            findings.append(
                EnvFinding(TYPE_MISMATCH, key, f"{key}: expected {entry.type}, got {shown}")
            )
    if report_extra:
        for key in candidate:
            if key in contract:
                continue
            shown = mask_value(str(candidate[key]), is_sensitive_name(key))
            findings.append(
                EnvFinding(EXTRA, key, f"{key}: undocumented key (value {shown})")
            )
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_report(findings: Iterable[EnvFinding]) -> str:
    """Render findings one per line as ``kind: message``; ``""`` when there are none."""
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
