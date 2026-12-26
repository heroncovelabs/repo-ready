"""Check a runtime environment against the contract in a ``.env.example``.

Pure standard library.  :func:`parse_env_example` turns ``.env.example`` text
into :class:`EnvEntry` records and :func:`check_env_contract` validates a
candidate mapping (for example ``os.environ``) against them, returning an
:class:`EnvContractReport` of sorted :class:`EnvContractFinding` records.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted; an unquoted value ends at a ``#`` preceded by whitespace.  The
inline comment may carry annotations:

- ``type: NAME`` where ``NAME`` is one of :data:`TYPES` (default ``string``);
- ``optional``: the key may be absent from the candidate mapping.

For example ``PORT=8000  # type: int optional``.  Malformed lines, unknown
types and duplicate keys raise :class:`ValueError` naming the line number.

Findings and masking
--------------------
Each finding has a ``kind`` (one of :data:`KINDS`), the ``key`` concerned and
a ``message``.  Findings are sorted by kind in :data:`KINDS` order, then key.
``secret`` values must be non-empty; ``string`` accepts anything.  The report
also carries ``values``, a key-sorted ``(key, shown)`` view of the candidate.

A value is shown (``repr``-quoted) in messages and ``values`` only when its
key is neither annotated ``secret`` nor sensitive by name (see
:func:`is_sensitive_key`); otherwise :data:`MASK` is shown instead, so raw
secrets never reach diagnostics.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvEntry",
    "check_env_contract",
    "is_sensitive_key",
    "parse_env_example",
]

#: Supported ``# type:`` annotations.
TYPES: tuple[str, ...] = ("string", "int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
TYPE_MISMATCH = "type_mismatch"
EXTRA_KEY = "extra_key"
KINDS: tuple[str, ...] = (MISSING_KEY, TYPE_MISMATCH, EXTRA_KEY)

#: Fixed-width replacement for masked values; it never reveals their length.
MASK = "****"

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)")
_INLINE_COMMENT_RE = re.compile(r"(?:^|\s)#")
_TYPE_RE = re.compile(r"\btype\s*:\s*(?P<type>\w+)")
_OPTIONAL_RE = re.compile(r"\boptional\b")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

# Matched anywhere in the upper-cased key name.
_SENSITIVE_SUBSTRINGS = (
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "APIKEY",
    "PRIVATE",
)
# Matched against whole ``_``-separated parts of the key name.
_SENSITIVE_PARTS = frozenset({"KEY", "PWD", "AUTH", "SALT", "DSN"})


@dataclass(frozen=True)
class EnvEntry:
    """One documented key from a ``.env.example``."""

    key: str
    type: str = "string"
    required: bool = True
    line: int = 0
    # Kept out of repr so example secrets are not echoed when debugging.
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_key(self.key)


@dataclass(frozen=True)
class EnvContractFinding:
    """A single contract violation."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted findings and a masked, key-sorted view of the candidate values."""

    findings: tuple[EnvContractFinding, ...]
    values: tuple[tuple[str, str], ...] = ()

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        """Render one ``kind: message`` line per finding."""
        return "\n".join(f"{f.kind}: {f.message}" for f in self.findings)


def is_sensitive_key(key: str) -> bool:
    """Return whether ``key`` looks like it names a secret."""
    upper = key.upper()
    if any(token in upper for token in _SENSITIVE_SUBSTRINGS):
        return True
    return any(part in _SENSITIVE_PARTS for part in upper.split("_"))


def parse_env_example(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env.example`` text into entries in file order."""
    entries: list[EnvEntry] = []
    seen: set[str] = set()
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(line)
        if match is None or not _KEY_RE.fullmatch(match["key"]):
            raise ValueError(f"line {number}: expected KEY=VALUE")
        key = match["key"]
        if key in seen:
            raise ValueError(f"line {number}: duplicate key {key}")
        seen.add(key)
        value, comment = _split_value(match["rest"], number)
        type_match = _TYPE_RE.search(comment)
        type_name = type_match["type"] if type_match else "string"
        if type_name not in TYPES:
            raise ValueError(f"line {number}: unknown type {type_name!r} for {key}")
        entries.append(
            EnvEntry(
                key=key,
                type=type_name,
                required=_OPTIONAL_RE.search(comment) is None,
                line=number,
                default=value,
            )
        )
    return tuple(entries)


def check_env_contract(
    example: str | Iterable[EnvEntry], env: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``env`` against ``example`` text or parsed entries."""
    entries = parse_env_example(example) if isinstance(example, str) else tuple(example)
    documented = {entry.key: entry for entry in entries}
    findings: list[EnvContractFinding] = []
    for key, entry in documented.items():
        if key not in env:
            if entry.required:
                findings.append(
                    EnvContractFinding(MISSING_KEY, key, f"{key} is required but not set")
                )
            continue
        if not _matches_type(env[key], entry.type):
            shown = _display(env[key], entry.sensitive)
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH, key, f"{key} expected {entry.type}, got {shown}"
                )
            )
    for key in env:
        if key not in documented:
            shown = _display(env[key], is_sensitive_key(key))
            findings.append(
                EnvContractFinding(
                    EXTRA_KEY,
                    key,
                    f"{key}={shown} is set but not documented in .env.example",
                )
            )
    findings.sort(key=lambda f: (KINDS.index(f.kind), f.key))
    values = tuple(
        (key, _display(env[key], _key_sensitive(key, documented))) for key in sorted(env)
    )
    return EnvContractReport(tuple(findings), values)


def _key_sensitive(key: str, documented: Mapping[str, EnvEntry]) -> bool:
    entry = documented.get(key)
    return entry.sensitive if entry is not None else is_sensitive_key(key)


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def _split_value(rest: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into its value and inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {number}: unterminated quoted value")
        trailing = rest[end + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return rest[1:end], trailing[1:]
    match = _INLINE_COMMENT_RE.search(rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return _INT_RE.fullmatch(value) is not None
    if type_name == "bool":
        return value.lower() in _BOOL_VALUES
    if type_name == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(_SCHEME_RE.fullmatch(parts.scheme) and parts.netloc)
    if type_name == "secret":
        return value != ""
    return True
