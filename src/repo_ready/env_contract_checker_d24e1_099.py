"""Check a runtime environment mapping against its ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvExampleEntry` records, and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning an :class:`EnvContractReport`.

The template
------------
Blank lines and full-line ``#`` comments are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted; an unquoted value ends at whitespace followed by ``#``.  The
trailing comment may carry a type annotation ``# type: <type>`` where
``<type>`` is one of :data:`TYPES`; unannotated keys are ``str``.  A key whose
example value is empty is required; a key with a non-empty example value has a
usable default and is optional.  Malformed lines, unknown types and duplicate
keys raise :class:`EnvExampleError`, whose message never quotes the line.

Diagnostics
-----------
Each :class:`EnvDiagnostic` has a ``kind`` (one of :data:`KINDS`), the ``key``
concerned and a ``message``.  Diagnostics are sorted by kind in :data:`KINDS`
order, then key.  Values of ``secret``-annotated keys and of keys whose name
looks sensitive (see :func:`is_sensitive_name`) are always rendered as
:data:`MASK`, so raw secrets never appear in any diagnostic output.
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
    "EnvExampleEntry",
    "EnvExampleError",
    "check_env_contract",
    "format_report",
    "is_sensitive_name",
    "parse_env_example",
]

#: Supported type annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Diagnostic kinds, in report order.
MISSING_KEY = "missing_key"
TYPE_MISMATCH = "type_mismatch"
EXTRA_KEY = "extra_key"
KINDS: tuple[str, ...] = (MISSING_KEY, TYPE_MISMATCH, EXTRA_KEY)

#: Fixed-width placeholder shown instead of a sensitive value.
MASK = "****"

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)", re.IGNORECASE)
_SENSITIVE_PARTS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "COOKIE",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "SESSION",
        "TOKEN",
    }
)
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT_RE = re.compile(r"[+-]?\d+")


class EnvExampleError(ValueError):
    """Raised when a ``.env.example`` file cannot be parsed."""


@dataclass(frozen=True)
class EnvExampleEntry:
    """One documented variable from a ``.env.example`` file."""

    key: str
    default: str
    type: str
    line: int

    @property
    def required(self) -> bool:
        return self.default == ""

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """A single contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted diagnostics from :func:`check_env_contract`."""

    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def by_kind(self, kind: str) -> tuple[EnvDiagnostic, ...]:
        return tuple(d for d in self.diagnostics if d.kind == kind)


def is_sensitive_name(key: str) -> bool:
    """Return whether ``key`` names a value that should never be displayed."""
    return any(part in _SENSITIVE_PARTS for part in key.upper().split("_"))


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise EnvExampleError(f"line {lineno}: unterminated quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {lineno}: unexpected text after quoted value")
        return raw[1:end], rest[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :]


def parse_env_example(text: str) -> tuple[EnvExampleEntry, ...]:
    """Parse ``.env.example`` text into entries in file order."""
    entries: list[EnvExampleEntry] = []
    seen: set[str] = set()
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise EnvExampleError(f"line {lineno}: expected KEY=VALUE")
        if key in seen:
            raise EnvExampleError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(raw, lineno)
        type_match = _TYPE_RE.search(comment)
        type_name = type_match.group(1).lower() if type_match else "str"
        if type_name not in TYPES:
            raise EnvExampleError(f"line {lineno}: unknown type {type_name!r} for {key}")
        seen.add(key)
        entries.append(EnvExampleEntry(key, value, type_name, lineno))
    return tuple(entries)


def _is_valid_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", parts.scheme) and parts.netloc)


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return _INT_RE.fullmatch(value) is not None
    if type_name == "bool":
        return value.lower() in _BOOL_VALUES
    if type_name == "url":
        return _is_valid_url(value)
    return True


def _display(key: str, value: str, sensitive: bool) -> str:
    return MASK if sensitive or is_sensitive_name(key) else repr(value)


def check_env_contract(
    entries: tuple[EnvExampleEntry, ...] | list[EnvExampleEntry],
    candidate: Mapping[str, str],
) -> EnvContractReport:
    """Validate ``candidate`` against the documented ``entries``."""
    documented = {entry.key: entry for entry in entries}
    diagnostics: list[EnvDiagnostic] = []
    for entry in documented.values():
        value = candidate.get(entry.key)
        if value is None or value == "":
            if entry.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING_KEY, entry.key, f"{entry.key}: required key is missing")
                )
            continue
        if not _matches_type(value, entry.type):
            shown = _display(entry.key, value, entry.sensitive)
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH,
                    entry.key,
                    f"{entry.key}: expected {entry.type}, got {shown}",
                )
            )
    for key in candidate:
        if key not in documented:
            shown = _display(key, candidate[key], False)
            diagnostics.append(
                EnvDiagnostic(EXTRA_KEY, key, f"{key}: undocumented key (value {shown})")
            )
    diagnostics.sort(key=lambda d: (KINDS.index(d.kind), d.key))
    return EnvContractReport(tuple(diagnostics))


def format_report(report: EnvContractReport) -> str:
    """Render ``report`` as one ``kind: message`` line per diagnostic."""
    if report.ok:
        return "env contract OK"
    return "\n".join(f"{d.kind}: {d.message}" for d in report.diagnostics)
