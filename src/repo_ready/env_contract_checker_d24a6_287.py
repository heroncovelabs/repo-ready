"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract text; :func:`check_env_contract` validates a candidate mapping (for
example ``os.environ``) against it and returns a :class:`CheckResult` whose
diagnostics never contain a raw secret value.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=VALUE``, optionally prefixed with ``export``.
  ``KEY`` must match ``[A-Za-z_][A-Za-z0-9_]*``.
- ``VALUE`` may be single- or double-quoted; a ``#`` inside quotes is part of
  the value.  In an unquoted value a ``#`` preceded by whitespace (or at the
  start of the value) begins a comment.
- The trailing comment may carry a type annotation, ``# type: int``, where the
  type is one of :data:`TYPES`.  Keys without an annotation are ``str``.
- Every key is required unless its comment contains the word ``optional``,
  for example ``# type: int, optional``.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number only, so the offending line's content is never echoed.

Diagnostics
-----------
Each :class:`Diagnostic` has a ``kind`` (one of :data:`KINDS`), the ``key``
and a ``message``.  Diagnostics are sorted by kind in :data:`KINDS` order, then
key.  A value shown in a message is replaced by :data:`MASK` when the key is
annotated ``secret`` or its name looks sensitive (see :func:`is_sensitive_name`).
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
    "CheckResult",
    "Diagnostic",
    "EnvEntry",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types; ``str`` is the default for unannotated keys.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for secret or sensitive values; fixed length, so it leaks nothing.
MASK = "****"

_LINE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|TOKEN|CREDENTIAL|PRIVATE_?KEY|API_?KEY|ACCESS_?KEY|AUTH"
)
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def secret(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One problem found by :func:`check_env_contract`; holds no raw values."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


@dataclass(frozen=True)
class CheckResult:
    """The sorted diagnostics of one check."""

    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        """Return a one-line-per-diagnostic report, or ``"ok"`` when clean."""
        if self.ok:
            return "ok"
        return "\n".join(str(diagnostic) for diagnostic in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``DB_PASSWORD``, ``API_KEY``...)."""
    return bool(_SENSITIVE_NAME.search(name.upper()))


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end < 0:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return raw[1:end], rest[1:].strip()
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :].strip()


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, a duplicate key or an unknown type.
    """
    entries: dict[str, EnvEntry] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE.match(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        name = match.group(1)
        if name in entries:
            raise ValueError(f"line {line_no}: duplicate key {name!r}")
        value, comment = _split_value(match.group(2), line_no)
        annotation = _TYPE_ANNOTATION.search(comment)
        type_name = annotation.group(1).lower() if annotation else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {type_name!r} for {name!r}")
        entries[name] = EnvEntry(
            name=name,
            default=value,
            type=type_name,
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
        )
    return entries


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return bool(_INT.match(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOLS
    if type_name == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return bool(value)
    return True


def _shown(value: str, secret: bool) -> str:
    return repr(MASK) if secret else repr(value)


def check_env_contract(
    contract: Mapping[str, EnvEntry], candidate: Mapping[str, str]
) -> CheckResult:
    """Validate ``candidate`` against a contract from :func:`parse_env_example`.

    Reports required keys absent from ``candidate`` (:data:`MISSING`), keys in
    ``candidate`` the contract does not document (:data:`EXTRA`) and values
    that do not match their annotated type (:data:`TYPE_MISMATCH`).
    """
    diagnostics: list[Diagnostic] = []
    for name, entry in contract.items():
        if name not in candidate:
            if entry.required:
                diagnostics.append(
                    Diagnostic(MISSING, name, f"required key {name!r} is not set")
                )
            continue
        value = candidate[name]
        if not _matches_type(value, entry.type):
            diagnostics.append(
                Diagnostic(
                    TYPE_MISMATCH,
                    name,
                    f"key {name!r} expected {entry.type}, got {_shown(value, entry.secret)}",
                )
            )
    for name in candidate:
        if name not in contract:
            diagnostics.append(
                Diagnostic(EXTRA, name, f"key {name!r} is not documented in .env.example")
            )
    diagnostics.sort(key=lambda item: (_KIND_ORDER[item.kind], item.key))
    return CheckResult(tuple(diagnostics))
