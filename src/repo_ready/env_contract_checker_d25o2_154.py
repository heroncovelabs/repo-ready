"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvContractEntry` records and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning an :class:`EnvContractReport`.

The template
------------
Blank lines and full-line ``#`` comments are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted; an unquoted value ends at a `` #`` inline comment.  The inline
comment may carry an annotation:

- ``type: <name>`` where ``<name>`` is one of :data:`TYPES` (default ``str``);
- the word ``optional``, marking the key as not required.

For example ``PORT=8080  # type: int`` or ``DEBUG=false # type: bool optional``.
A malformed line, an unknown type or a duplicate key raises :class:`ValueError`.

Diagnostics
-----------
Each :class:`EnvContractFinding` has a ``kind`` (one of :data:`KINDS`), the
``key`` concerned and a ``message``.  Values of ``secret``-typed keys and of
keys whose name looks sensitive (see :func:`is_sensitive_name`) are replaced by
:data:`MASK` in every message, so raw secrets never reach diagnostic output.
Findings are sorted by kind in :data:`KINDS` order, then by key.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "EnvContractEntry",
    "EnvContractFinding",
    "EnvContractReport",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Supported annotation types.
TYPES = ("str", "int", "bool", "url", "secret")

#: Finding kinds, in report order.
KINDS = ("missing", "type_mismatch", "extra")

#: Replacement shown instead of a sensitive value.
MASK = "********"

_TRUE_FALSE = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"^(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE|CREDENTIAL|AUTH|DSN",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvContractEntry:
    """One key documented in a ``.env.example`` file."""

    key: str
    example: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; ``message`` never holds a raw sensitive value."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted findings of a contract check."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def by_kind(self, kind: str) -> tuple[EnvContractFinding, ...]:
        return tuple(f for f in self.findings if f.kind == kind)

    def format(self) -> str:
        """Render the report as plain text, one finding per line."""
        if self.ok:
            return "env contract OK"
        return "\n".join(f"{f.kind}: {f.message}" for f in self.findings)


def is_sensitive_name(key: str) -> bool:
    """Return whether ``key`` looks like it names a credential."""
    return _SENSITIVE_RE.search(key) is not None


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when sensitive."""
    return MASK if sensitive else repr(value)


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into its value and inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        value, tail = rest[1:end], rest[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, tail[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    value, sep, comment = rest.partition(" #")
    return value.strip(), comment if sep else ""


def parse_env_example(text: str) -> tuple[EnvContractEntry, ...]:
    """Parse ``.env.example`` text into entries in file order."""
    entries: list[EnvContractEntry] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if match is None or not _KEY_RE.fullmatch(match["key"]):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        key = match["key"]
        if key in seen:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        seen.add(key)
        value, comment = _split_value(match["rest"].strip(), line_no)
        type_match = _TYPE_RE.search(comment)
        type_name = type_match[1].lower() if type_match else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {type_name!r} for {key}")
        entries.append(
            EnvContractEntry(
                key=key,
                example=value,
                type=type_name,
                required=_OPTIONAL_RE.search(comment) is None,
                line=line_no,
            )
        )
    return tuple(entries)


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _TRUE_FALSE
    if type_name == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme) and parts.scheme.isascii() and bool(parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def check_env_contract(
    contract: str | Iterable[EnvContractEntry],
    env: Mapping[str, str],
) -> EnvContractReport:
    """Validate ``env`` against ``contract`` (``.env.example`` text or entries)."""
    entries = parse_env_example(contract) if isinstance(contract, str) else tuple(contract)
    documented = {entry.key for entry in entries}
    findings: list[EnvContractFinding] = []
    for entry in entries:
        if entry.key not in env:
            if entry.required:
                findings.append(
                    EnvContractFinding("missing", entry.key, f"{entry.key} is required but not set")
                )
            continue
        value = env[entry.key]
        if not _matches_type(value, entry.type):
            shown = mask_value(value, entry.sensitive)
            findings.append(
                EnvContractFinding(
                    "type_mismatch",
                    entry.key,
                    f"{entry.key} expected {entry.type}, got {shown}",
                )
            )
    for key in env:
        if key not in documented:
            findings.append(
                EnvContractFinding("extra", key, f"{key} is not documented in .env.example")
            )
    order = {kind: index for index, kind in enumerate(KINDS)}
    findings.sort(key=lambda f: (order[f.kind], f.key))
    return EnvContractReport(tuple(findings))
